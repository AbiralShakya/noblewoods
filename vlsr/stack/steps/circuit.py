"""Your circuit: the blocks it can stand in for."""


def data():
    from vlsr.circuit_parts import BLOCKS
    names = {"mac:bf16": "BF16 multiply-add cell", "mac:int8": "INT8 multiply-add cell", "sram": "SRAM macro", "lane": "Vector lane", "bus": "Bus to the SRAM", "hbm_phy": "HBM interface"}
    return {"blocks": [{"id": k, "name": v, "is": BLOCKS[k][0], "timed": k not in ("bus", "hbm_phy")} for k, v in names.items()]}
