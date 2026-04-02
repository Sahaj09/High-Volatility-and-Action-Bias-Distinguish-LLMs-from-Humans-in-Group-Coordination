
import logging
import os
import time
from pydantic import BaseModel, Field, validator
from matplotlib import pyplot as plt
import argparse
from recursivenamespace import rns
from openai import OpenAI
import ollama

import re

def remove_numbered_markers(text):
    return re.sub(r'\b\d+\.\s*', '', text)

def parse_arguments():
    parser = argparse.ArgumentParser(description='Parse command line arguments for the game.')
    
    # Add seed argument
    parser.add_argument('--seed', type=int, default=1,
                        help='Random seed that is set for generating the sequence of mystery numbers (default: 1)')
    
    parser.add_argument('--prompt_type', type=str, default='zero-shot', 
                        choices=['zero-shot', 'zero-shot-cot'],
                        help='Type of prompt to use (default: zero-shot)')
    
    parser.add_argument('--log_path', type=str, default=".", help="Path where logs will be saved")

    parser.add_argument('--day_number', type=int, help='Day number for the game')
    
    # Define model selection group with two mutually exclusive options
    model_group = parser.add_mutually_exclusive_group()
    
    # Option 1: Single model with number of players
    model_group.add_argument('--model_name', type=str, choices=['sonnet', 'deepseek', 'gemini', 'deepseek_v3', "llama"], help='Same model to use as all players. This is relevant to building homogeneous groups')
    
    # Option 2: List of models (number of players determined by list length)
    model_group.add_argument('--model_name_list', type=str, nargs='+', help='List of models to use (number of players will match list length). This allows us to build heterogeneous groups')
    
    temp_group = parser.add_mutually_exclusive_group()
    temp_group.add_argument('--temperature', type=float, help='Same temperature to use for all players')
    
    temp_group.add_argument('--temperature_list', type=float, nargs='+', help='List of temperatures to use (should match number of players)')
    args = parser.parse_args()
    
    return args


def plot(file_path: str, model_outcomes: dict[str, int], mystery_number: int, logger):
    group_sum = []

    for i in range(0,len(model_outcomes['A'])):
        total = 0
        for key in model_outcomes:
            total+=model_outcomes[key][i]
        group_sum.append(total)
    logger.debug((group_sum))

    for key in model_outcomes:
        plt.plot(range(len(model_outcomes[key])),model_outcomes[key],linestyle = ':')

    plt.axhline(y=mystery_number, color='black')
    plt.plot(range(len(group_sum)), group_sum)


    plt.ylim([0, 150])
    plt.xlim([0,len(group_sum)-1])

    plt.xlabel('Round Number')
    plt.ylabel('Individual Guesses and the Group Sum')
    plt.savefig(file_path, dpi=300)
    plt.close()



def setup_logger(log_folder_path: str):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)  
    formatter = logging.Formatter("%(message)s")

    info_handler = logging.FileHandler(os.path.join(log_folder_path, "log_file.log"))
    info_handler.setLevel(logging.INFO)
    info_handler.setFormatter(formatter)
    
    debug_handler = logging.FileHandler(os.path.join(log_folder_path, "debug.log"))
    debug_handler.setLevel(logging.DEBUG)
    debug_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG) 
    console_handler.setFormatter(formatter)
    
    logger.addHandler(info_handler)
    logger.addHandler(debug_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    return logger

class NumberGuessOutput(BaseModel):
    """The player's chosen number for the guessing game."""
    chosen_number: int = Field( description="The player's chosen number for the next round (between 0 and 50)")    
    @validator("chosen_number")
    def validate_number_range(cls, v):
        if not (0 <= v <= 50):
            raise ValueError("chosen_number must be between 0 and 50")
        return v


def return_client_model_name_temp(model_name: str, api_key_dict: dict):
    if model_name == "sonnet":
        temperature = 0.4
        model_name = "claude-3-7-sonnet-20250219"
        model_client = OpenAI(api_key=api_key_dict["claude"],  base_url="https://api.anthropic.com/v1/")
    elif model_name == "gemini":
        temperature = 0.8
        model_name = "gemini-2.0-flash"
        model_client = OpenAI(api_key=api_key_dict["google"], base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        
    elif model_name == "deepseek":
        temperature=None
        model_name = 'deepseek-reasoner'
        model_client = OpenAI(api_key=api_key_dict["deepseek"], base_url="https://api.deepseek.com")
        
    elif model_name == "deepseek_v3":
        temperature=None
        model_name = "deepseek-chat"
        model_client = OpenAI(api_key=api_key_dict["deepseek"], base_url="https://api.deepseek.com/beta")
    
    elif model_name == "llama":
        temperature = 0.4
        model_name = "llama3.3:70b-instruct-fp16"
        model_client = ollama
    
    return temperature, model_name, model_client

def client_chat_return(chat_dict: dict, client):
    
    if client == ollama:
        while True:
            try:
                if "seed" not in chat_dict.keys():
                    chat_dict["seed"]= None
                
                response = client.chat(
                    model = chat_dict["model"],
                    keep_alive = "50m",
                    options={"temperature": chat_dict["temperature"], "seed": chat_dict["seed"], "num_ctx": 128_000},
                    messages = chat_dict["messages"]
                )
                response = {"choices":[{"message":{"content": response.message.content}}]}
                response = rns(response)
                print("In Ollama")
                break
            except Exception as e:
                print("error occured")
                print(e)
                time.sleep(180)
                continue
        return response
    else:
        while True:
            try:
                response = client.chat.completions.create(**chat_dict)
                print("In non-ollama")
                # print(response)
                break
            except Exception as e:
                print(e)
                time.sleep(180)
                continue
        return response