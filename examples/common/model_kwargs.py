import ast
from typing import Any, Dict, List, Optional


def parse_model_kwargs(pairs: Optional[List[str]] = None) -> Dict[str, Any]:
    """Parse `KEY=VALUE` strings into keyword arguments for the model constructor.

    A value is a Python literal when it parses as one (`16`, `False`, `None`, `(2, 3)`), and a string otherwise.
    """
    kwargs = dict()
    for pair in pairs or []:
        key, sep, value = pair.partition('=')
        if not sep or not key:
            raise ValueError(f'Expected KEY=VALUE, got {pair!r}')
        try:
            kwargs[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            kwargs[key] = value
    return kwargs
