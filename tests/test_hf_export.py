# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""hf_hub on a tiny checkpoint shaped like a v5 release file. It has three adaptors: two summary heads, an attn_rope
feature head with RoPE keys, and a feature-only head; one shared CLS token; nonzero pos_usage. The HF model equals
torch.hub, also after save_pretrained and a trust_remote_code load through transformers. CPU, no network.
transformers caches the loaded code under its HF modules cache (as every trust_remote_code load does)."""
import json
import os
import sys
from argparse import Namespace

import pytest
import torch

transformers = pytest.importorskip('transformers')

import hf_hub  # noqa: E402
import hubconf  # noqa: E402
from radio.adaptor_attn import AttnFDHeadRoPE  # noqa: E402
from radio.adaptor_base import RadioOutput  # noqa: E402
from radio.adaptor_mlp import MLP, MLP2  # noqa: E402
from radio.vision_transformer_navit import RoPE2D  # noqa: E402
from radseg_fixtures import EMBED_DIM, tiny_checkpoint  # noqa: E402

# A trust_remote_code load runs the bundle again as transformers_modules.*, so its timm models register again.
pytestmark = pytest.mark.filterwarnings('ignore:Overwriting .* in registry')

TEACHERS = [
    {'name': 'a', 'type': 'generic', 'use_summary': True},
    {'name': 'rope', 'type': 'generic', 'use_summary': True, 'spatial_mlp_version': 'attn'},
    {'name': 'feat', 'type': 'generic', 'use_summary': False},
]
ADAPTORS = ['a', 'rope', 'feat']
VERSION = 'c-radio_v5-h'


def _checkpoint(tmp_path):
    """tiny_checkpoint with the 'rope' teacher's feature head replaced by an AttnFDHeadRoPE (RoPE keys, like v5's
    siglip2 head), pos_usage counts, and the args' `pos_embed_mode='crop'` and `navit` flag, like a v5 release file.
    The head's LayerScale is 1, so that its attention, and so its RoPE, shows in the 'rope' features."""
    path = tiny_checkpoint(tmp_path / 'chk.pth.tar', TEACHERS, cls_token_per_teacher=False)
    chk = torch.load(path, map_location='cpu', weights_only=False)
    chk['args'].pos_embed_mode = 'crop'
    chk['args'].navit = True
    sd = chk['state_dict']
    for k in [k for k in sd if k.startswith('_feature_projections.1.')]:
        del sd[k]
    torch.manual_seed(5)
    head = AttnFDHeadRoPE(EMBED_DIM, 64, 16, init_values=1.0)
    sd.update({f'_feature_projections.1.{k}': v for k, v in head.state_dict().items()})
    sd['base_model.patch_generator.pos_usage'] = torch.full((8, 8), 3.0)
    torch.save(chk, path)
    return path


def _saved(tmp_path):
    path = _checkpoint(tmp_path)
    model = hf_hub.build_hf_model(path, VERSION, ADAPTORS)
    out = tmp_path / 'hf'
    hf_hub.save_hf_model(model, str(out))
    return path, model, out


def _assert_equal(rows):
    assert rows and all(r['same_shape'] and r['max_abs'] < 1e-6 for r in rows), rows


def test_hf_model_matches_hub(tmp_path):
    path = _checkpoint(tmp_path)
    model = hf_hub.build_hf_model(path, VERSION, ADAPTORS)
    assert model.adaptors['feat'].head_mlp is None
    assert isinstance(model.adaptors['rope'].feat_mlp, AttnFDHeadRoPE)
    assert model.radio_model.summary_idxs.tolist() == [0]
    rows = hf_hub.compare_with_hub(model, path, ADAPTORS, [(32, 48), (64, 64)], 'cpu')
    _assert_equal(rows)
    assert {r['key'] for r in rows} >= {'a.summary', 'rope.features', 'feat.features', 'backbone.summary'}
    assert not any(r['key'] == 'feat.summary' for r in rows)  # None on both sides


def test_compare_with_hub_inputs_vary_over_the_image(tmp_path):
    path = _checkpoint(tmp_path)
    model = hf_hub.build_hf_model(path, VERSION)
    inputs, forward = [], model.forward

    def recording_forward(x, **kwargs):
        inputs.append(x)
        return forward(x, **kwargs)

    model.forward = recording_forward
    _assert_equal(hf_hub.compare_with_hub(model, path, [], [(32, 48)], 'cpu'))
    [x] = inputs
    assert not torch.equal(x[..., 0, :], x[..., 1, :]) and not torch.equal(x[..., 0], x[..., 1])


def test_adaptor_config_keeps_teacher_1_apart_from_teacher_10():
    teachers = [dict(name=f't{i}', type='generic') for i in range(11)]
    state = dict()
    for i, output_dim in ((1, 16), (10, 32)):
        for k, v in MLP2(EMBED_DIM, 64, output_dim).state_dict().items():
            state[f'_heads.{i}.{k}'] = state[f'_feature_projections.{i}.{k}'] = v
    config, adaptor_state = hf_hub.adaptor_config(Namespace(teachers=teachers, mlp_version='v2'), state, 't1')
    keys = MLP2(EMBED_DIM, 64, 16).state_dict().keys()
    assert set(adaptor_state) == {f'{kind}.{k}' for kind in ('summary', 'feature') for k in keys}
    assert config['summary']['output_dim'] == config['feature']['output_dim'] == 16 and config['head_idx'] == 1


def test_adaptor_config_reads_the_teacher_mlp_version():
    # Without `summary_mlp_version`, a teacher's `mlp_version` sets its summary head, as in `GenericAdaptor`.
    teachers = [dict(name='t0', type='generic', mlp_version='v1')]
    state = {f'_heads.0.{k}': v for k, v in MLP(EMBED_DIM, 64, 16).state_dict().items()}
    state.update({f'_feature_projections.0.{k}': v for k, v in MLP2(EMBED_DIM, 64, 16).state_dict().items()})
    config, _ = hf_hub.adaptor_config(Namespace(teachers=teachers, mlp_version='v2'), state, 't0')
    assert config['summary']['version'] == 'v1' and config['feature']['version'] == 'v2'


def test_round_trip_through_transformers(tmp_path):
    path, model, out = _saved(tmp_path)
    config = transformers.AutoConfig.from_pretrained(str(out), trust_remote_code=True)
    assert config.adaptor_names is None and set(config.adaptor_configs) == set(ADAPTORS)
    config.adaptor_names = ADAPTORS
    loaded = transformers.AutoModel.from_pretrained(str(out), config=config, trust_remote_code=True).eval()
    fresh = RoPE2D(EMBED_DIM // 16, rope_fraction=0.75)
    rope = [m for m in loaded.modules() if type(m).__name__ == 'RoPE2D']
    assert rope and all(torch.equal(m.inv_freq, fresh.inv_freq) and torch.equal(m.rope_mask, fresh.rope_mask)
                        for m in rope)
    x = torch.rand(2, 3, 32, 48)
    with torch.no_grad():
        _assert_equal(hf_hub.compare_outputs(loaded(x), model(x)))
        backbone_only = transformers.AutoModel.from_pretrained(str(out), trust_remote_code=True).eval()
        _assert_equal(hf_hub.compare_outputs(backbone_only(x), hubconf.radio_model(version=path).eval()(x)))


def test_pos_embed_mode_through_from_pretrained(tmp_path):
    path, _, out = _saved(tmp_path)
    loaded = transformers.AutoModel.from_pretrained(str(out), trust_remote_code=True, pos_embed_mode='crop').eval()
    assert loaded.model.patch_generator.pos_embed_mode == 'crop'
    x = torch.rand(1, 3, 32, 48)
    hub = hubconf.radio_model(version=path, pos_embed_mode='crop').eval()
    with torch.no_grad():
        _assert_equal(hf_hub.compare_outputs(loaded(x), hub(x)))
    with pytest.raises(ValueError):
        transformers.AutoModel.from_pretrained(str(out), trust_remote_code=True, pos_embed_mode='stretch')


def test_compare_with_hub_reads_the_mode_of_a_remote_code_model(tmp_path):
    path, _, out = _saved(tmp_path)
    loaded = transformers.AutoModel.from_pretrained(str(out), trust_remote_code=True, pos_embed_mode='crop').eval()
    assert type(loaded).__module__.startswith('transformers_modules')  # the bundle's classes, not radio's
    _assert_equal(hf_hub.compare_with_hub(loaded, path, [], [(32, 48)], 'cpu'))


def test_list_input_and_nchw(tmp_path):
    path = _checkpoint(tmp_path)
    model = hf_hub.build_hf_model(path, VERSION, ADAPTORS)
    hub = hubconf.radio_model(version=path, adaptor_names=ADAPTORS).eval()
    images = [torch.rand(3, 32, 48), torch.rand(3, 64, 32)]
    with torch.no_grad():
        _assert_equal(hf_hub.compare_outputs(model(images), hub(images)))
        a, b = model(images[0][None], feature_fmt='NCHW'), hub(images[0][None], feature_fmt='NCHW')
    for name in ADAPTORS + ['backbone']:
        assert torch.equal(a[name].features, b[name].features)


_UNCOMPARED = dict(shape=None, same_shape=False, max_abs=None, min_cos=None, close=False)


def test_compare_outputs_covers_the_outputs_of_both_sides():
    s, f = torch.ones(1, 8), torch.ones(1, 4, 8)
    rows = hf_hub.compare_outputs({'backbone': RadioOutput(s, f), 'a': RadioOutput(s, f)},
                                  {'backbone': RadioOutput(s, f), 'b': RadioOutput(None, f)})
    assert [r['key'] for r in rows] == ['backbone.summary', 'backbone.features', 'b', 'a']
    assert rows[1]['same_shape'] and rows[1]['max_abs'] == 0.0 and rows[1]['close']
    assert rows[2:] == [dict(key='b', **_UNCOMPARED), dict(key='a', **_UNCOMPARED)]  # an output on one side only


def test_compare_outputs_pairs_list_elements_by_index():
    s, f = torch.ones(2, 8), [torch.ones(4, 8), torch.ones(2, 8)]
    rows = hf_hub.compare_outputs({'backbone': RadioOutput(s, f)}, {'backbone': RadioOutput(s, f[:1])})
    assert [r['key'] for r in rows] == ['backbone.summary', 'backbone.features[0]', 'backbone.features[1]']
    assert rows[1]['same_shape'] and rows[1]['max_abs'] == 0.0
    assert rows[2] == dict(key='backbone.features[1]', **_UNCOMPARED)  # no partner: lists of different lengths
    rows = hf_hub.compare_outputs({'backbone': RadioOutput(s, f)}, {'backbone': RadioOutput(s, torch.ones(2, 4, 8))})
    assert rows[1:] == [dict(key='backbone.features', **_UNCOMPARED)]  # a list on one side only


def test_compare_outputs_rows_hold_every_field():
    rows = hf_hub.compare_outputs({'backbone': RadioOutput(torch.ones(1, 8), torch.ones(1, 4, 8))},
                                  {'backbone': RadioOutput(None, torch.ones(1, 5, 8))})
    assert rows == [dict(key='backbone.summary', **_UNCOMPARED),  # None on one side
                    dict(key='backbone.features', **dict(_UNCOMPARED, shape=[1, 4, 8]))]  # different shapes


def _assert_close_per_token(got, want):
    """Every output of `want` has a partner in `got` with cosine >= 0.99 per token (summaries: per image)."""
    for name, (summary, features) in want.items():
        pairs = [(got[name].features, features)] + ([] if summary is None else [(got[name].summary, summary)])
        for g, w in pairs:
            cos = torch.nn.functional.cosine_similarity(g.float(), w.float(), dim=-1)
            assert g.shape == w.shape and float(cos.min()) >= 0.99, (name, cos)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16], ids=['bfloat16', 'half'])
@pytest.mark.parametrize('source', ['hub', 'hf'])
def test_module_casts(tmp_path, source, dtype):
    """`radio_model` and the HF model, with the attn_rope head, after `.to(torch.bfloat16)` / `.half()`: the RoPE tables
    stay float32, and a CPU forward of fp32 images is close to the float32 model's (cosine >= 0.99 per token). Without
    autocast, the backbone's outputs are in the cast dtype and the adaptors' stay fp32."""
    path = _checkpoint(tmp_path)

    def build():
        if source == 'hub':
            return hubconf.radio_model(version=path, adaptor_names=ADAPTORS).eval()
        return hf_hub.build_hf_model(path, VERSION, ADAPTORS).eval()

    ref, model = build(), build()
    model = model.half() if dtype == torch.float16 else model.to(torch.bfloat16)
    rope = [m for m in model.modules() if isinstance(m, RoPE2D)]
    assert rope and all(m.inv_freq.dtype == torch.float32 for m in rope)
    assert model.adaptors['rope'].feat_mlp.blocks[0].attn.qkv.weight.dtype == dtype
    x = torch.rand(2, 3, 32, 48)
    with torch.no_grad():
        got = model(x)
        _assert_close_per_token(got, ref(x))
    for name, (summary, features) in got.items():
        want = dtype if name == 'backbone' else torch.float32
        assert features.dtype == want and (summary is None or summary.dtype == want), name
    assert got['feat'].summary is None and got['backbone'].summary is not None


def test_from_pretrained_in_bf16(tmp_path):
    """`from_pretrained(..., torch_dtype=torch.bfloat16)`, how HF users ask for bf16 weights: the RoPE tables are
    float32 and the forward is close to the float32 model's (cosine >= 0.99 per token)."""
    _, model, out = _saved(tmp_path)
    config = transformers.AutoConfig.from_pretrained(str(out), trust_remote_code=True)
    config.adaptor_names = ADAPTORS
    loaded = transformers.AutoModel.from_pretrained(str(out), config=config, trust_remote_code=True,
                                                    torch_dtype=torch.bfloat16).eval()
    assert torch.bfloat16 in {p.dtype for p in loaded.parameters()}
    rope = [m for m in loaded.modules() if type(m).__name__ == 'RoPE2D']
    assert rope and all(m.inv_freq.dtype == torch.float32 for m in rope)
    x = torch.rand(2, 3, 32, 48)
    with torch.no_grad():
        _assert_close_per_token(loaded(x), model(x))


def test_saved_bundle_imports(tmp_path):
    from transformers.dynamic_module_utils import get_imports
    _, _, out = _saved(tmp_path)
    names = {p.name for p in out.iterdir()}
    assert {'config.json', 'preprocessor_config.json', 'hf_model.py', 'vision_transformer_navit.py',
            'adaptor_attn.py'} <= names
    assert any(n.endswith('.safetensors') for n in names)
    for f in out.glob('*.py'):
        assert not set(get_imports(str(f))) & {'radio', 'hubconf', 'internal'}, f.name
    assert json.loads((out / 'config.json').read_text())['auto_map'] == {'AutoConfig': 'hf_model.RADIOConfig',
                                                                         'AutoModel': 'hf_model.RADIOModel'}


def test_hf_model_imports_every_bundle_module_itself():
    """Loading a local directory, transformers copies only the modules that hf_model.py imports directly into its
    modules cache. So hf_model.py imports every module of the bundle (the closure of its relative imports) itself.
    The check reads the source files only, so what the modules cache already holds cannot hide a missing import."""
    from transformers.dynamic_module_utils import get_relative_import_files, get_relative_imports
    from radio import hf_model
    closure = {os.path.splitext(os.path.basename(f))[0] for f in get_relative_import_files(hf_model.__file__)}
    assert set(get_relative_imports(hf_model.__file__)) == closure


def test_preprocessor_config_is_v4s():
    assert hf_hub.preprocessor_config((512, 512)) == {
        "crop_size": {"height": 512, "width": 512}, "do_center_crop": False, "do_convert_rgb": True,
        "do_normalize": False, "do_rescale": True, "do_resize": False, "image_processor_type": "CLIPImageProcessor",
        "processor_class": "CLIPProcessor", "resample": 3, "size": {"shortest_edge": 512}}


def test_cli_saves(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    out = tmp_path / 'cli'
    monkeypatch.setattr(sys, 'argv', ['hf_hub.py', '--checkpoint-path', path, '--version', VERSION,
                                      '--adaptor-names', ','.join(ADAPTORS), '--device', 'cpu',
                                      '--compare-sizes', '32x48', '--save-dir', str(out)])
    hf_hub.main()
    assert (out / 'config.json').exists() and (out / 'preprocessor_config.json').exists()


def test_push_includes_the_preprocessor_config(tmp_path, monkeypatch):
    model = hf_hub.build_hf_model(_checkpoint(tmp_path), VERSION, ADAPTORS)
    pushed = dict()

    def push_to_hub(self, repo_id, **kwargs):
        # As transformers' push_to_hub: write the files with `self.save_pretrained`, then upload them (here: record).
        out = tmp_path / 'pushed'
        self.save_pretrained(str(out), max_shard_size='50GB')
        config = json.loads((out / 'config.json').read_text())
        pushed.update(kwargs, repo_id=repo_id, files={p.name for p in out.iterdir()},
                      adaptor_names=config['adaptor_names'])
        return 'commit'

    monkeypatch.setattr(type(model), 'push_to_hub', push_to_hub)
    assert hf_hub.push_hf_model(model, 'org/repo', commit_message='message') == 'commit'
    assert {'config.json', 'preprocessor_config.json', 'hf_model.py'} <= pushed['files']
    assert pushed['repo_id'] == 'org/repo' and pushed['commit_message'] == 'message' and pushed['create_pr']
    assert pushed['adaptor_names'] is None and model.config.adaptor_names == ADAPTORS
    assert 'save_pretrained' not in vars(model)


def test_cli_fails_on_a_difference(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    monkeypatch.setattr(hf_hub, 'compare_with_hub', lambda *a, **k: [dict(key='backbone.summary', close=False)])
    monkeypatch.setattr(sys, 'argv', ['hf_hub.py', '--checkpoint-path', path, '--version', VERSION, '--device', 'cpu',
                                      '--save-dir', str(tmp_path / 'never')])
    with pytest.raises(SystemExit) as e:
        hf_hub.main()
    assert e.value.code == 1 and not (tmp_path / 'never').exists()
