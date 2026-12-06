from pathlib import Path

PARENT_DIR_NAME ='result'
EXP_PARENT_DIR = Path(f"src/pagerag/eval/{PARENT_DIR_NAME}")

def create_experiment_dir()->Path:
    '''Create New Experiment Directory and Returns the Path.
    Follows hardcoded format for experiment directory.
    Example: \'experiment_1\''''
    exp_number =[]

    if not EXP_PARENT_DIR.exists():
        EXP_PARENT_DIR.mkdir(parents=True)
        print(f"Parent Experiment Directory created '{PARENT_DIR_NAME}' ")

    for sub_directory in EXP_PARENT_DIR.iterdir():
        if sub_directory.is_dir() and sub_directory.name.lower().startswith('experiment_') :
            experiment_num =sub_directory.name.split("_")[1]
            if experiment_num.isdigit():
                exp_number.append(int(experiment_num))

    new_num = max(exp_number,default=0) +1 
    exp_dir_name = f"experiment_{new_num}"
    exp_path = EXP_PARENT_DIR/exp_dir_name
    exp_path.mkdir(exist_ok=False)
    return exp_path

if __name__ == "__main__":
    create_experiment_dir()