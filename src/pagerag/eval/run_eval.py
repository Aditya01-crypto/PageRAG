'''Runs your generation +  evaluation pipeline'''
from pagerag.eval.evaluation.eval_runner import run_eval
from pagerag.eval.evaluation.recovery import recover_evalfailed_results
from pagerag.eval.generation.recovery import recover_failed_results
from pagerag.eval.generation.runner import run_experiment
from pagerag.eval.generation.experiment_manager import create_experiment_dir
from pagerag.eval.generation.experiment_config import ExperimentConfig,get_experiment_config,EvalConfig
from pathlib import Path
from pagerag.eval.recovery_utils import load_recovery_config,MissingExperimentDirectory,get_previous_evaluation_result_path,get_previous_generation_result_path
from pagerag.eval.reporting.report_generation import generate_report
from rich.console import Console
import asyncio
from typing import Literal

console = Console()
PipelineStage =Literal["gen","eval"]
stages = {"gen","eval"}

async def gen_pipeline(exp_dir:Path,exp_config:ExperimentConfig)->Path:
    console.rule("[bold cyan]Generation Pipeline Begins[/bold cyan]")
    generation_pipeline_result_path = await run_experiment(destination=exp_dir,exp_config=exp_config)
    console.rule("[bold green]Generation Pipeline Ends[/bold green]")
    return generation_pipeline_result_path

async def eval_pipeline(gen_pipe_result_path:Path,exp_dir:Path,eval_config:EvalConfig,resume_eval:bool=False)->Path:
    console.rule("\n[bold yellow]Evaluation Pipeline Starts[/bold yellow]")
    eval_pipeline_result_path = await run_eval(gen_pipe_result_path=gen_pipe_result_path,eval_config=eval_config,destination_dir=exp_dir,resume_eval=resume_eval)
    console.rule("\n[bold green]Evaluation Pipeline Ends[/bold green]")
    return eval_pipeline_result_path

async def main(exp_dir:Path|None=None,pipeline:PipelineStage|None=None,retry:bool=False,resume_eval:bool=False)->None:
    if retry:
        if not exp_dir:
            raise ValueError("In retry phase , exp_dir should be specified")
        exp_config = load_recovery_config(exp_dir)

        if not pipeline:
            prev_gen_result_path= get_previous_generation_result_path(exp_dir)
            await recover_failed_results(prev_gen_result_path,exp_config)
            prev_eval_result_path = get_previous_evaluation_result_path(exp_dir)
            await recover_evalfailed_results(prev_gen_result_path,prev_eval_result_path,exp_config)
        elif pipeline.lower() not in stages:
            raise ValueError(f"given pipeline parameter '{pipeline}' value is unkown")
        elif pipeline.lower() == "gen":
            prev_gen_result_path= get_previous_generation_result_path(exp_dir)
            await recover_failed_results(prev_gen_result_path,exp_config)
        else:
            prev_gen_result_path= get_previous_generation_result_path(exp_dir)
            prev_eval_result_path = get_previous_evaluation_result_path(exp_dir)
            await recover_evalfailed_results(prev_gen_result_path,prev_eval_result_path,exp_config)
    else:
        if not exp_dir:
            exp_dir = create_experiment_dir()
            exp_config = get_experiment_config()

            if not pipeline:
                gen_result = await gen_pipeline(exp_dir,exp_config)
                eval_config = exp_config.eval_config
                await eval_pipeline(gen_result,exp_dir,eval_config)

            elif pipeline.lower() not in stages:
                raise ValueError(f"given pipeline parameter '{pipeline}' value is unkown")

            elif pipeline.lower() == 'gen':
                await gen_pipeline(exp_dir,exp_config)

            else:
                raise ValueError(f"Eval pipeline stage cannot work without Generation Pipeline Result")
        else:
            try:
                exp_config = load_recovery_config(exp_dir)
            except MissingExperimentDirectory:
                print(f"Given experiment Directory doesn't exist,given : {exp_dir}")
                return
            except ValueError :
                print(f"config.json is either missing or empty. Falling back to default.yaml configuration")
                exp_config = get_experiment_config()
            if not pipeline:
                gen_result = await gen_pipeline(exp_dir,exp_config)
                eval_config = exp_config.eval_config
                await eval_pipeline(gen_result,exp_dir,eval_config)
            elif pipeline.lower() not in stages:
                raise ValueError(f"given pipeline parameter '{pipeline}' value is unkown")
            elif pipeline.lower() == "gen":
                gen_result = await gen_pipeline(exp_dir,exp_config)

            else:
                eval_config = exp_config.eval_config
                prev_gen_result_path= get_previous_generation_result_path(exp_dir)
                await eval_pipeline(prev_gen_result_path,exp_dir,eval_config,resume_eval)


if __name__ == "__main__":
    exp_dir = Path('src/pagerag/eval/result/experiment_1')
    asyncio.run(main(exp_dir=exp_dir,pipeline='eval',resume_eval=True))
    generate_report(exp_dir,show=False)