import pandas as pd
batch_counter = 1

def run_automatic_mode(current_batch):
    print(current_batch)
    faults_auto = current_batch[current_batch['Fault_Type'] != 'Optimal']

    if not faults_auto.empty:
        faults_detected = True
        print("\nFault Detected in Automatic Mode!")
        print(faults_auto[['Fault_Type', 'Action_Description']])

    # Save the current batch to a separate CSV file after detecting and resolving the faults
    batch_filename = f'batch_{batch_counter}_resolved_auto.csv'
    current_batch.to_csv(batch_filename, index=False)
    print(f"\nBatch {batch_counter} saved to CSV: {batch_filename}")
