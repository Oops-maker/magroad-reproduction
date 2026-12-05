import yaml
from addict import Dict
from datetime import datetime
import os

def load_config(path):
    with open(path) as file:
        config_dict = yaml.safe_load(file)
    return Dict(config_dict)

def wildroad_wandb_logger(config, job_type, **metadata):
    from pytorch_lightning.loggers import WandbLogger

    return WandbLogger(
        project="2026_12_1_SAMROAD++_Reproduction",
        entity="779881036-wuhan-university-of-technology",
        group="wildroad-samroadpp",
        job_type=job_type,
        config={**config.to_dict(), **metadata},
        log_model=False,
    )


def create_output_dir_and_save_config(output_dir_prefix, config, specified_dir=None):
    if specified_dir:
        output_dir = specified_dir
    else:
        # Generate the output directory name with the current timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"{output_dir_prefix}_{timestamp}"
    
    # Create the directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Define the path for the config file
    config_path = os.path.join(output_dir, "config.yaml")
    
    # Save the config as a YAML file
    with open(config_path, 'w') as file:
        yaml.dump(config.to_dict(), file)
    
    return output_dir