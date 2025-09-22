import subprocess
import os
import time
from datetime import datetime

def run_scripts_in_folder(folder_path, scripts_list, sleep_time, log_file):
    for script in scripts_list:
        script_path = os.path.join(folder_path, script)
        message = f'Executing {folder_path}/{script}...'
        print(message)
        log_file.write(message + '\n')
        
        try:
            # Execute Python file
            result = subprocess.run(['python', script_path], check=True)
            message = f'{script} execution completed'
            print(message)
            log_file.write(message + '\n')
            
            # Rest after each file execution
            message = f'Resting for {sleep_time} seconds...'
            print(message)
            log_file.write(message + '\n')
            time.sleep(sleep_time)
            message = 'Rest completed, proceeding to the next script\n'
            print(message)
            log_file.write(message + '\n')
                
        except subprocess.CalledProcessError as e:
            message = f'Error occurred while executing {script}: {e}\n'
            print(message)
            log_file.write(message)
        except FileNotFoundError:
            message = f'File not found: {script}\n'
            print(message)
            log_file.write(message)

def main():
    # Create log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'execution_log_{timestamp}.txt'
    
    # Define configuration for two folders
    folders_config = {

        'code': {
            'path': 'code',
            # 'scripts': [''],

            'scripts': ['Radar_main_qt(三取二距離)雙路徑優化選方法v5_3min平均滑動.py','Radar_main_qt(三取二距離)雙路徑優化選方法v5_4min平均滑動.py'],

            'sleep_time': 60
        },
        'deeplearning': {
            'path': 'deeplearning',
            'scripts': [''],

            # 'scripts': ['simulation_training_data_gen.py'],
            # 'scripts': ['training_data_prepare_only_radar多濾波器_3min.py', 'training_data_prepare_only_radar多濾波器_4min'],
            # 'scripts': ['train_10s.py'],
            'sleep_time': 60
        },
        
    }
    
    # Open the log file
    with open(log_filename, 'w', encoding='utf-8') as log_file:
        # Write the start time
        start_time = f'Start time: {datetime.now()}\n'
        print(start_time)
        log_file.write(start_time)
        
        # Get the list of all folders
        folders = list(folders_config.keys())
        
        # Execute scripts in each folder sequentially
        for i, folder_name in enumerate(folders):
            config = folders_config[folder_name]
            message = f'\nStarting to execute scripts in the {folder_name} folder...\n'
            print(message)
            log_file.write(message)
            
            run_scripts_in_folder(
                config['path'],
                config['scripts'],
                config['sleep_time'],
                log_file
            )
            
            message = f'\nAll scripts in the {folder_name} folder have been executed\n'
            print(message)
            log_file.write(message)
            
            # If not the last folder, rest before switching folders
            if i < len(folders) - 1:
                message = f'Resting for {config["sleep_time"]} seconds before switching folders...\n'
                print(message)
                log_file.write(message)
                time.sleep(config["sleep_time"])
                message = 'Rest completed, preparing to execute scripts in the next folder\n'
                print(message)
                log_file.write(message)
            
            message = '='*50 + '\n'
            print(message)
            log_file.write(message)
        
        # Write the end time
        end_time = f'End time: {datetime.now()}\n'
        print(end_time)
        log_file.write(end_time)

if __name__ == '__main__':
    main()
