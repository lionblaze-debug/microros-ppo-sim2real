"""Run the missing paired seed-789101 8-epoch PPO continuation control."""
import torch
from algorithm_v17.stability_train import run


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(789101, "epochs8_control", 8)
