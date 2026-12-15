'''Runs your generation +  evaluation pipeline'''
from pagerag.eval.evaluation.eval_runner import run_eval
from pagerag.eval.evaluation.recovery import recover_evalfailed_results
from pagerag.eval.generation.recovery import recover_failed_results
from pagerag.eval.generation.runner import run_experiment
from pagerag.eval.generation.experiment_manager import create_experiment_dir
from pagerag.eval.generation.experiment_config import ExperimentConfig,get_experiment_config,EvalConfig
from pathlib import Path
from pagerag.eval.recovery_utils import load_recovery_config,MissingExperimentDirectory,get_previous_evaluation_result_path,get_previous_generation_result_path
from pagerag.eval.reporting.report_generation import generate_report,compare_experiment
from rich.console import Console
import asyncio
from typing import Literal,cast
import argparse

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

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pagerag-eval",
        description="Run PageRAG generation and evaluation pipelines, retry failed items, resume evaluations, or generate reports.",
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=None,
        help="Path to the experiment directory. Created automatically if omitted on a new run.",
    )
    parser.add_argument(
        "--pipeline",
        choices=["gen", "eval"],
        default=None,
        help="Pipeline stage to run ('gen' or 'eval'). Omit to run both sequentially.",
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Retry items marked as failed in existing generation or evaluation JSONL results (requires --exp-dir).",
    )
    parser.add_argument(
        "--resume-eval",
        action="store_true",
        help="Resume an incomplete evaluation run against existing generation results.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate the evaluation report for --exp-dir instead of running a pipeline.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="When used with --report, generate the report without opening/displaying it.",
    )

    # for experiment comparison
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Path to the baseline results directory"
    )
    parser.add_argument(
        "--cand-dir",
        type= Path,
        default=None,
        help="Path to the candidate results directory to evaluate"
    )
    parser.add_argument(
        '--cmp',
        action="store_true",
        help="Compare candidate experiment metrics against the baseline experiment"
    )

    return parser

def cli_entrypoint() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.report:
            if not args.exp_dir :
                raise ValueError("Report generation requires exp_dir , specify it via --exp-dir")
            report_dir = args.exp_dir 

            generate_report(exp_dir=report_dir, show=not args.no_show)
            return
        elif args.cmp:
            if not args.base_dir:
                raise ValueError("Comparing Experiment results require base directory, specify it via --base-dir")
            if not args.cand_dir:
                raise ValueError("Comparing Experiment results requires candidate directory to compare with , specify it via --cand-dir")
            base_dir = args.base_dir
            cand_dir = args.cand_dir
            compare_experiment(base_dir=base_dir,candidate_dir=cand_dir)
            return
        pipeline_stage = cast(PipelineStage | None, args.pipeline)
        asyncio.run(
            main(
                exp_dir=args.exp_dir,
                pipeline=pipeline_stage,
                retry=args.retry,
                resume_eval=args.resume_eval,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

if __name__ == "__main__":
    cli_entrypoint()