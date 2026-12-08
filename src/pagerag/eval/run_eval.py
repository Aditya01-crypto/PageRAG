'''Runs your generation +  evaluation pipeline'''
from pagerag.eval.evaluation.eval_runner import run_eval
from pagerag.eval.generation.runner import run_experiment
from pagerag.eval.generation.experiment_manager import create_experiment_dir
from pagerag.eval.generation.experiment_config import ExperimentConfig,get_experiment_config
from pathlib import Path
from pagerag.eval.recovery_utils import load_recovery_config,save_recovery_result
from rich.console import Console
import asyncio
console = Console()

async def main(experiment_config_path:Path|str = "src/pagerag/eval/configs/default.yaml"):

    exp_config = get_experiment_config(experiment_config_path)
    exp_dir = create_experiment_dir()
    eval_config = exp_config.eval_config
    console.rule("[bold cyan]Generation Pipeline Begins[/bold cyan]")
    generation_pipeline_result = await run_experiment(destination=exp_dir,exp_config=exp_config)
    console.rule("[bold green]Generation Pipeline Ends[/bold green]")

    console.rule("\n[bold yellow]Evaluation Pipeline Starts[/bold yellow]")
    await run_eval(gen_pipe_result_path=generation_pipeline_result,eval_config=eval_config,destination_dir=exp_dir)
    console.rule("\n[bold green]Evaluation Pipeline Ends[/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
