# macOS lets a program have only 256 files and connections open at once. A measurement loads from several archives at the same time and needs more,
# otherwise whatever is opened last fails with "Too many open files".
try:
    import resource
except ImportError:  # Windows has no such limit
    pass
else:
    _now, _highest = resource.getrlimit(resource.RLIMIT_NOFILE)
    if 0 <= _now < 1024:  # -1 = unlimited
        resource.setrlimit(resource.RLIMIT_NOFILE, (1024 if _highest < 0 else min(1024, _highest), _highest))
