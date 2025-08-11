import pandas as pd
batch_counter = 1
def run_manual_mode(current_batch, predictions_df):
    print(current_batch)
    faults = current_batch[current_batch['Fault_Type'] != 'Optimal']

    if not faults.empty:
        faults_detected = True
        print("\nFault Detected in Manual Mode!")
        print(faults[['Fault_Type', 'Action_Description']])

        for _, fault_to_resolve in faults.iterrows():
            print(f"\nResolving Fault: {fault_to_resolve['Fault_Type']}")
            user_input = input("Enter /action description: ")

            fault_index = fault_to_resolve.name
            predictions_df.at[fault_index, 'Action_Description'] = user_input

        # Save the current batch to a separate CSV file after detecting and resolving the faults
        batch_filename = f'batch_{batch_counter}_resolved_manual.csv'
        current_batch.to_csv(batch_filename, index=False)
        print(f"\nBatch {batch_counter} saved to CSV: {batch_filename}")
