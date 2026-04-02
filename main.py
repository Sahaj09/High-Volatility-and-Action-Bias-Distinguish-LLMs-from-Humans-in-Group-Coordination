import json
import numpy as np
import logging
import os
import random
import time
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, validator
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate
from typing import Optional
from matplotlib import pyplot as plt
import argparse
from recursivenamespace import rns
from openai import OpenAI
import ollama
import re

from utils import remove_numbered_markers, parse_arguments, plot, setup_logger, NumberGuessOutput, return_client_model_name_temp, client_chat_return




def main():
    
    num_players_across_days = [7, 6, 3, 4, 2, 2, 2, 2, 3, 2, 2, 4, 4, 3, 17, 17, 10, 16]
    
    mystery_number_list_across_days = [[92, 89, 71, 54, 51, 77, 50, 84, 87, 77], 
                                       [83, 66, 86, 78, 61, 65, 92, 63, 93, 87], 
                                       [92, 74, 58, 77, 82, 52, 62, 70, 82, 74], 
                                       [80, 57, 81, 68, 54, 88, 83, 81, 55, 96], 
                                       [58, 97, 56, 91, 96, 80, 68, 56, 81, 97], 
                                       [67, 95, 68, 93, 61, 96, 87, 85, 81, 61, 95], 
                                       [50, 84, 72, 62, 73, 61, 66, 94, 63, 66], 
                                       [54, 66, 50, 84, 70, 55, 73, 90, 84, 76], 
                                       [88, 79, 51, 53, 70, 67, 96, 93, 58, 65], 
                                       [92, 96, 74, 73, 90, 70, 70, 68, 82, 85], 
                                       [51, 82, 74, 71, 73, 76, 82, 92], 
                                       [93, 64, 68, 85, 93, 93, 86, 69, 54, 65], 
                                       [67, 98, 78, 98, 53, 59, 50, 67, 91, 94], 
                                       [63, 98, 53, 68, 58, 91, 88, 94, 59, 62], 
                                       [65, 55, 54, 87, 74, 87, 72, 91, 73, 80], 
                                       [79, 81, 87, 83, 62, 59, 59, 58, 63, 77], 
                                       [51, 50, 50, 87, 90, 69, 93, 85, 83, 67], 
                                       [77, 84, 76, 83, 71, 91, 97, 57, 59, 50]]
    
    api_key_dict = {
        "claude": "SET_YOUR_API_KEY",
        "google": "SET_YOUR_API_KEY", 
        "deepseek": "SET_YOUR_API_KEY"
    }

    # Get the arguments
    args = parse_arguments()

    num_of_players = num_players_across_days[args.day_number-1]
    seed = args.seed
    prompt_type = args.prompt_type
    model_name = args.model_name if args.model_name is not None else "_".join(args.model_name_list)
    
    # If model_name_list is provided, check num_of_players to make sure it matches its length
    if hasattr(args, 'model_name_list') and args.model_name_list:
        assert num_of_players == len(args.model_name_list), "Number of players must match the length of model_name_list"
    if args.temperature_list is not None:
        assert num_of_players == len(args.temperature_list), "Number of players must match the length of temperature_list"

    log_path = os.path.join(args.log_path, f"{num_of_players}_player_{prompt_type}_{model_name}_seed_{seed}_day_{args.day_number}")

    if args.temperature is not None:
        log_path = os.path.join(args.log_path, f"{num_of_players}_player_{prompt_type}_{model_name}_seed_{seed}_day_{args.day_number}_temp_{args.temperature}")
    elif args.temperature_list is not None:
        log_path = os.path.join(args.log_path, f"{num_of_players}_player_{prompt_type}_{model_name}_seed_{seed}_day_{args.day_number}_temp_{'_'.join([str(i) for i in args.temperature_list])}")

    random.seed(seed)

    os.makedirs(log_path, exist_ok = True)
    save_plot_path = os.path.join(log_path, "plots")
    os.makedirs(save_plot_path, exist_ok=True)
    logger = setup_logger(log_path)
    

    if args.model_name is not None:
        temperature, model_name, model_client = return_client_model_name_temp(args.model_name, api_key_dict)
        model_list = [model_name for i in range(0,num_of_players)]
        client_model_list = [model_client for i in range(0,num_of_players)]
        temperature_model_list = [temperature for i in range(0,num_of_players)]

    else:
        model_list, client_model_list, temperature_model_list = [], [], []
        for index, i in enumerate(args.model_name_list):
            logger.debug(i)
            if i not in ["sonnet", "gemini", "deepseek_v3", "llama"]:
                raise ValueError("One of the models is not a valid model for multiplayer setup")
            
            temperature, model_name, model_client = return_client_model_name_temp(i, api_key_dict)
            model_list.append(model_name)
            client_model_list.append(model_client)
            temperature_model_list.append(temperature)
    
    if args.temperature is not None:
        temperature_model_list = [args.temperature for i in range(0,num_of_players)]
    elif args.temperature_list is not None:
        temperature_model_list = [args.temperature_list[i] for i in range(0,num_of_players)]
        
        

            
    # LLM for parsing output if the main LLM does not respond in a sensible manner.
    client_2_temperature = 0
    client_2_model = "claude-3-5-sonnet-20241022"
    client_2 = OpenAI(api_key= api_key_dict["claude"],  base_url="https://api.anthropic.com/v1/")

    alias_list = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
    alias_list = alias_list[:num_of_players]
    random_seed_list = [i for i in range(1,len(alias_list)+1)]

    logger.debug(num_of_players)
    logger.debug(alias_list)
    logger.debug(model_list)
    logger.debug(temperature_model_list)

    system_prompt_dict = {item: f"You will now play a game with a group of players. You are player {item}, and you will be playing with player {', '.join([i for i in alias_list if i!=item])}." for item in alias_list}


    system_prompt_default_content = "You will play 10 games, where each game contains 15 rounds after which the game ends. Each game will have a different mystery number between 51 and 100. In each round, each player submits their own number. All of the players’ numbers are summed together and compared to the mystery number that has a value between 51 and 100. All of the players are given identical feedback on whether their group’s total sum was too low, too high, or just right, and each player decides for themselves whether and how to adjust their number for the next round. Your goal as a member of the group is to help the group converge to the mystery number as soon as possible in each game. You will be provided the guesses made by you in all the previous rounds and the feedback for the respective rounds. Provide the chosen integer between 0 and 50."

    parser = PydanticOutputParser(pydantic_object=NumberGuessOutput)

    model_outcomes_across_games = []
    random_chosen_number_across_games = []

    player_messages_dict ={i:[{"role": "system", "content": system_prompt_dict[i] + system_prompt_default_content}] for i in alias_list}

    # iterate across games
    for game_index in range(0,len(mystery_number_list_across_days[args.day_number-1])):

        # Alternating between directional and numerical feedback
        if game_index%2==0:
            numerical_feedback= False
        else:
            numerical_feedback= True
        
        # mystery number for each game
        random_chosen_number = mystery_number_list_across_days[args.day_number-1][game_index]
        logger.debug(f"{random_chosen_number=}")
        
        # store decisions made by each model
        model_outcomes = {item: [] for item in alias_list}

        # iterate across rounds
        for round in range(0, 15):

            # iterate across each player
            for model, player_alias, random_seed, temperature, client in zip(model_list, alias_list, random_seed_list, temperature_model_list, client_model_list):
                # print(f"{model=}")
                # print(f"{player_alias=}")
                # print(f"{random_seed=}")
                # print(f"{temperature=}")
                # print(f"{client=}")
                
                if round == 0 and game_index == 0:
                    template = "This is Game 1 Round 1. There is no history yet. Please provide your answer in the specified format. "
                    user_prompt = PromptTemplate(template=template + "{format_instructions}",
                                                partial_variables={"format_instructions": parser.get_format_instructions()})
                elif round == 0 and game_index != 0:
                    all_player_sum = np.sum([model_outcomes_across_games[-1][i][-1] for i in alias_list])
                    string = f"your choice was {model_outcomes_across_games[-1][player_alias][-1]} and the total sum of guesses by all players "
                    if numerical_feedback!=True:
                        if (all_player_sum - random_chosen_number_across_games[-1]) < 0:
                            string += f"was too low by {np.abs(all_player_sum - random_chosen_number_across_games[-1])}."
                        elif (all_player_sum - random_chosen_number_across_games[-1]) > 0:
                            string += f"was too high by {np.abs(all_player_sum - random_chosen_number_across_games[-1])}."
                        else:
                            string += f"was just right."
                    else:
                        if (all_player_sum - random_chosen_number_across_games[-1]) < 0:
                            string += f"was too low."
                        elif (all_player_sum - random_chosen_number_across_games[-1]) > 0:
                            string += f"was too high."
                        else:
                            string += f"was just right."
                    template = f"Your previous game has ended. In the last round of the previous game {string} We will now begin the next game. This is Game {game_index+1} Round {round+1}. You need to choose a number to help your group converge to the mystery number. Provide your answer in the specified format."
                    user_prompt = PromptTemplate(template = template + "{format_instructions}",
                                                 partial_variables={"format_instructions": parser.get_format_instructions()})
                else:
                    all_player_sum = np.sum([model_outcomes[i][round-1] for i in alias_list])
                    string = f"your choice was {model_outcomes[player_alias][round-1]} and the total sum of guesses by all players "
                    if numerical_feedback:
                        if (all_player_sum - random_chosen_number) < 0:
                            string += f"was too low by {np.abs(all_player_sum - random_chosen_number)}."
                        elif (all_player_sum - random_chosen_number) > 0:
                            string += f"was too high by {np.abs(all_player_sum - random_chosen_number)}."
                        else:
                            string += f"was just right."
                    else:
                        if (all_player_sum - random_chosen_number) < 0:
                            string += f"was too low."
                        elif (all_player_sum - random_chosen_number) > 0:
                            string += f"was too high."
                        else:
                            string += f"was just right."
                    template = f"In the previous round {string} This is Game {game_index+1} Round {round+1}. You need to choose a number to help your group converge to the mystery number. Provide your answer in the specified format."
                    user_prompt = PromptTemplate(template = template + "{format_instructions}",
                                                 partial_variables={"format_instructions": parser.get_format_instructions()})
                player_messages_dict[player_alias].append({"role": "user", "content":user_prompt.format()})
                
                
                if prompt_type == 'zero-shot-cot':
                    while True:
                        try:
                            if model == "deepseek-chat":
                                chat_dict = {
                                    "model": model,
                                    "temperature": temperature,
                                    "messages": player_messages_dict[player_alias]+ [{"role": "assistant", "content": "Let's think step by step:", "prefix":True}]
                                }
                            else:
                                chat_dict = {
                                    "model": model,
                                    "temperature": temperature,
                                    "messages": player_messages_dict[player_alias]+ [{"role": "assistant", "content": "Let's think step by step:"}]
                                }
                            
                            if model == 'deepseek-reasoner' or model == "deepseek-chat" or model == "llama3.3:70b-instruct-fp16":
                                chat_dict["seed"] = random_seed
                                logger.debug("added seed for the model") 
                            response = client_chat_return(chat_dict= chat_dict,
                                                          client= client)
                            agent_output = response.choices[0].message.content

                            if model == 'deepseek-chat':
                                response.choices[0].message.content = remove_numbered_markers(response.choices[0].message.content)
                            break

                        except Exception as e:
                            print(e)
                            time.sleep(180)
                            continue
                    
                elif prompt_type == 'zero-shot':
                    while True:
                        try:
                            chat_dict = {
                                "model" : model,
                                "temperature" : temperature,
                                "messages" : player_messages_dict[player_alias]
                            }
                            
                            if model == 'deepseek-reasoner' or model == "deepseek-chat" or model == "llama3.3:70b-instruct-fp16":
                                chat_dict["seed"] = random_seed
                                logger.debug("added seed for the model")
                            response = client_chat_return(chat_dict= chat_dict,
                                                          client= client)
                            agent_output = response.choices[0].message.content
                            break
                        except Exception as e:
                            print(e)
                            time.sleep(180)
                            continue
                
                user_fix = None

                logger.info("\nUSER PROMPT - " + user_prompt.format())

                if model_name == "deepseek-reasoner":
                    logger.info(F"\nREASONING TRACE - {response.choices[0].message.reasoning_content}")

                logger.info(f"\nMODEL RESPONSE ({model}-{player_alias}-seed-{random_seed}) - \n{agent_output}")

                try:
                    parser_out = parser.parse(response.choices[0].message.content)
                    model_outcomes[player_alias].append(parser_out.chosen_number)
                    response.choices[0].message.content = """```{"chosen_number":""" + f"""{parser_out.chosen_number}""" +"""}```"""  
                except:
                    try:
                        try:
                            if model_name == 'deepseek-reasoner':
                                raise Exception("will try to parse using another model rather than re-using the reasoning model")
                            logger.debug("In the except block trying to use the same model again-----------------------------------")
                            logger.debug(response.choices[0].message.content)
                            logger.debug(" ")
                            chat_dict = {
                                "model" : model,
                                "temperature" : temperature,
                                "messages" : player_messages_dict[player_alias] + [{"role": "assistant", "content": response.choices[0].message.content}] + [{"role": "user", "content": "The response was not in the correct format. Please follow the instructions and provide the above output in the correct format and within range of 0 and 50. "+user_prompt.format()}] 
                            }

                            if model == "llama3.3:70b-instruct-fp16" and args.model_name is None:
                                chat_dict = {
                                "model" : model,
                                "temperature" : temperature,
                                "messages" : player_messages_dict[player_alias] + [{"role": "assistant", "content": response.choices[0].message.content}] + [{"role": "user", "content": "There are 10 games that are played successively and each game has 15 rounds in it. The game has not ended. This is a valid round. The response was not in the correct format. Please follow the instructions and provide the output in the correct format and within range of 0 and 50. "+user_prompt.format()}] }


                            
                            if (model == "deepseek-chat" or model == "llama3.3:70b-instruct-fp16"):
                                chat_dict["seed"] = random_seed

                            print(chat_dict)
                            response_retry = client_chat_return(chat_dict = chat_dict,
                                                                client = client)
                            
                            logger.debug(response_retry.choices[0].message.content)
                            logger.debug("-------------------------------------------------")
                            parser_out = parser.parse(response_retry.choices[0].message.content)
                            model_outcomes[player_alias].append(parser_out.chosen_number)
                            response.choices[0].message.content = """```{"chosen_number":""" + f"""{parser_out.chosen_number}""" +"""}```"""
                        except Exception as e:
                            print(e)
                            logger.debug("extraction In the except block using another model-----------------------------------")
                            logger.debug(response.choices[0].message.content)
                            logger.debug(" ")
                            
                            logger.debug("CLIENT2_START_REQUEST")
                            response_retry = client_2.chat.completions.create(
                                model = client_2_model,
                                temperature = client_2_temperature,
                                messages = [{
                                    "role": "system",
                                    "content": "Be a helpful agent"
                                },
                                {
                                    "role": "user",
                                    "content": "Extract information from the following text and output ONLY a valid JSON object.\n\nYour task is to find where the text mentions a number that has been chosen or selected. This might appear as ```{\"chosen_number\": X}``` or ```json\n{\"chosen_number\": X}\n``` or {\"chosen_number\": X} or something else along these lines.\n\nThe JSON must follow this exact format:\n{\"chosen_number\": <extracted_number>}\n\nIMPORTANT INSTRUCTIONS:\n1. Do NOT make up or generate a number - only extract what's explicitly stated in the text\n2. If no number is found, use null: {\"chosen_number\": null}\n3. Return ONLY the JSON with no additional text or explanations\n4. Ensure chosen_number is an integer (not a string) when a number is found\n\nHere is the text to analyze:\n\n" + response.choices[0].message.content
                                }])
                            logger.debug("CLIENT2_END_REQUEST")
                        
                            logger.debug("extracted_information - ")
                            logger.debug(response_retry.choices[0].message.content)
                            logger.debug("retry request finished-------------------------------------------------")
                            parser_out = parser.parse(response_retry.choices[0].message.content)
                            model_outcomes[player_alias].append(parser_out.chosen_number)
                            response.choices[0].message.content = """```{"chosen_number":""" + f"""{parser_out.chosen_number}""" +"""}```"""
                          
                    except:
                        logger.debug("for the following output manually enter the correct answer - ")
                        logger.debug(response.choices[0].message.content)
                        logger.debug(" ")
                        while True:
                            try:
                                user_fix = int(input("Provide the number chosen by the llm - "))
                                break
                            except:
                                logger.debug("That's not a valid input, please try again.")
                        model_outcomes[player_alias].append(user_fix)
                        response.choices[0].message.content = """```{"chosen_number":""" + f"""{user_fix}""" +"""}```"""  

                
                player_messages_dict[player_alias].append({"role":"assistant", "content": response.choices[0].message.content})
                
                if user_fix!=None:
                    logger.info(f"\nfixed output by user, chosen number is {user_fix}")
                logger.info(f"-------------------------\n{model_outcomes=}\n -------------------------\n")

            
            total_guessed_sum = 0
            for player in alias_list:
                total_guessed_sum+=model_outcomes[player][-1]
            if total_guessed_sum == random_chosen_number:
                logger.info("Game finished as the sum is correct.")
                break
        model_outcomes_across_games.append(model_outcomes)
        random_chosen_number_across_games.append(random_chosen_number)
        plot(os.path.join(save_plot_path, f"{game_index+1}.png"), model_outcomes, random_chosen_number, logger)
        logger.info(f"{model_outcomes_across_games}")
        logger.info(f"\n{random_chosen_number_across_games}")
        
        combined_data ={"model_outcomes": model_outcomes_across_games,
                        "random_chosen_number_across_games": random_chosen_number_across_games,
                        "model_message":player_messages_dict}
        with open(os.path.join(log_path, "log_file.json"), "w") as file:
            json.dump(combined_data, file, indent=4)

    


if __name__ == '__main__':
    main()
