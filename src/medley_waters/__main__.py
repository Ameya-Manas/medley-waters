"""python -m medley_waters doctor   (SPEC I-3)"""
import json
import sys


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("doctor", "algorithms"):
        print("usage: python -m medley_waters [doctor | algorithms]")
        return 2
    import medley_waters as mw

    if argv[0] == "algorithms":
        for a in mw.list_algorithms():
            flags = ",".join(f for f in ("gpu", "distributed") if a[f])
            print(f"{a['key']:<42} available={str(a['available']):<5} {flags}")
        return 0
    hw = mw.hardware()
    gpus = hw["local_gpus"]
    print("GPUs:", ", ".join(f"{g['name']} ({g['memory_mb']} MB)" for g in gpus) if gpus else "none found")
    print("Device policy:", hw["device_policy"], "(set MW_DEVICE=cpu|gpu|auto to change)")
    print("Backends:")
    for name, b in hw["backends"].items():
        state = "missing" if not b.get("installed") else (
            f"{b.get('version', '')} cuda_build={b.get('cuda_build')}")
        print(f"  {name:<10} {state}")
    print("Suggested install:", hw["install_hint"])
    if "--json" in argv:
        print(json.dumps(hw, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
