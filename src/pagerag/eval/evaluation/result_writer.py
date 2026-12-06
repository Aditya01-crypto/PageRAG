import json
import asyncio
from pathlib import Path

def _add_line(line:str,destination:Path):
    with open(destination,"a",encoding="utf-8") as file:
        file.write(line)

async def save_metric_result(data:dict,metric_destination:Path|str)->Path:
    metric_destination = Path(metric_destination)
    if not  metric_destination.is_dir():
        raise ValueError(f"given destionation doesn't exist , given path: {metric_destination}")
    
    line = json.dumps(data,ensure_ascii=False)+"\n"
    destination= metric_destination/"score.jsonl"
    await asyncio.to_thread(_add_line,line,destination)

    return destination

    