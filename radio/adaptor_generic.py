# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
from argparse import Namespace
import inspect

import torch
from torch import nn
import torch.nn.functional as F

from .adaptor_base import AdaptorBase, AdaptorInput, RadioOutput
from .adaptor_module_factory import create_mlp_from_state, create_mlp_from_config


class GenericAdaptor(AdaptorBase):
    def __init__(self, main_config: Namespace, adaptor_config, state, mlp_config=None):
        super().__init__()

        summary_mlp_version = main_config.mlp_version
        feature_mlp_version = getattr(main_config, 'spatial_mlp_version', None) or summary_mlp_version

        summary_extra_args = dict()
        spatial_extra_args = dict()
        ups = None
        ups_rank = None
        if adaptor_config is not None:
            ups = adaptor_config.get('fd_upsample_factor', None)
            ups_rank = adaptor_config.get('fd_upsample_rank', None)
            # A teacher's `mlp_version` sets its summary head, as in checkpoints from before `summary_mlp_version`.
            summary_mlp_version = adaptor_config.get(
                'summary_mlp_version', adaptor_config.get('mlp_version', summary_mlp_version))
            feature_mlp_version = adaptor_config.get('spatial_mlp_version', feature_mlp_version)
        elif mlp_config is not None:
            ups = mlp_config["feature"].get('upsample_factor', None)
            ups_rank = mlp_config["feature"].get('upsample_rank', None)
            if mlp_config.get("summary") is not None:
                summary_mlp_version = mlp_config["summary"].get('version', summary_mlp_version)
            feature_mlp_version = mlp_config["feature"].get('version', feature_mlp_version)
        if isinstance(summary_mlp_version, dict):
            d = summary_mlp_version.copy()
            new_type = d.pop('type')
            summary_mlp_version = new_type
            summary_extra_args.update(d)
        if ups is not None:
            spatial_extra_args['upsample_factor'] = ups
            spatial_extra_args['upsample_rank'] = ups_rank

        if state is not None:
            spectral_heads = getattr(main_config, 'spectral_heads', False)
            if any(k.startswith('summary.') for k in state):
                self.head_mlp = create_mlp_from_state(summary_mlp_version, state, 'summary.', spectral_weights=spectral_heads, is_summary=True, **summary_extra_args)
            else:
                # Release checkpoints drop summary heads that were never trained (teacher `use_summary: False`).
                self.head_mlp = None
            if self.head_mlp is None or not self.head_mlp.handles_summary_and_spatial:
                self.feat_mlp = create_mlp_from_state(feature_mlp_version, state, 'feature.', spectral_weights=spectral_heads, is_summary=False, **spatial_extra_args)
            else:
                self.feat_mlp = None
        else:
            assert mlp_config is not None, "Config must not be None if state is None"

            summary_config = mlp_config.get("summary")
            if summary_config is not None:
                self.head_mlp = create_mlp_from_config(
                    summary_mlp_version,
                    summary_config["input_dim"],
                    summary_config["hidden_dim"],
                    summary_config["output_dim"],
                    summary_config["num_inner"],
                    is_summary=True,
                    **summary_extra_args,
                )
            else:
                # Release checkpoints drop summary heads that were never trained (teacher `use_summary: False`).
                self.head_mlp = None
            if self.head_mlp is None or not self.head_mlp.handles_summary_and_spatial:
                feature_config = mlp_config["feature"]
                self.feat_mlp = create_mlp_from_config(
                    feature_mlp_version,
                    feature_config["input_dim"],
                    feature_config["hidden_dim"],
                    feature_config["output_dim"],
                    feature_config["num_inner"],
                    is_summary=False,
                    **spatial_extra_args,
                )
            else:
                self.feat_mlp = None

        # Dtype discovery without `parameters()`: an nn.DataParallel replica's `_parameters` are
        # empty whether or not the parameters are frozen, so `next(self.parameters())` raises
        # StopIteration there. Buffers are always broadcast and follow `.to(dtype=...)`.
        dtype_ref = self.head_mlp if self.head_mlp is not None else self.feat_mlp
        self.register_buffer('_dtype_anchor', torch.empty((), dtype=next(dtype_ref.parameters()).dtype), persistent=False)

    def forward(self, input: AdaptorInput) -> RadioOutput:
        dtype = self._dtype_anchor.dtype
        patch_shape = input.patch_shape
        if patch_shape is None:
            patch_shape = tuple(d // input.patch_size for d in input.images.shape[-2:])

        def head_extra_args():
            if 'grid_sizes' in inspect.signature(self.head_mlp.forward).parameters:
                return dict(grid_sizes=[patch_shape])
            return dict()

        if self.head_mlp is not None and self.head_mlp.handles_summary_and_spatial:
            summary, feat = self.head_mlp(
                input.summary.to(dtype=dtype),
                input.features.to(dtype=dtype),
                **head_extra_args(),
            )
        else:
            summary = None
            if self.head_mlp is not None:
                summary = self.head_mlp(input.summary.to(dtype=dtype), **head_extra_args()).to(dtype=input.summary.dtype)
            feat = self.feat_mlp(input.features.to(dtype=dtype), images=input.images, patch_size=input.patch_size).to(dtype=input.features.dtype)

        if input.feature_fmt == 'NCHW':
            ups = self.feat_mlp.upsample_factor if self.feat_mlp is not None else 1
            feat = (feat.reshape(feat.shape[0], patch_shape[0] * ups, patch_shape[1] * ups, feat.shape[2])
                        .permute(0, 3, 1, 2)
            )

        return RadioOutput(summary, feat)
