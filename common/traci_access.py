import sys

_TRA = None
_TOOLS_INSERTED = False


def get_traci(tools_path=None):
    global _TRA, _TOOLS_INSERTED
    if _TRA is None:
        if tools_path and not _TOOLS_INSERTED:
            tools_path = str(tools_path)
            if tools_path not in sys.path:
                sys.path.insert(0, tools_path)
            _TOOLS_INSERTED = True
        import traci

        _TRA = traci
    return _TRA


def set_traci(module):
    global _TRA
    _TRA = module


def reset_traci():
    global _TRA
    _TRA = None