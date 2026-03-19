import arff
import pandas as pd
import os

# Input ARFF file path
input_arff = 'datasets/Chronic_Kidney_Disease/chronic_kidney_disease.arff'
cleaned_arff = 'datasets/Chronic_Kidney_Disease/chronic_kidney_disease_clean.arff'
output_csv = 'datasets/Chronic_Kidney_Disease/chronic_kidney_disease.csv'

# Step 1: Clean trailing commas in data section
def clean_arff_file(original_path, cleaned_path):
    in_data_section = False
    cleaned_lines = []

    with open(original_path, 'r') as infile:
        for line in infile:
            if '@data' in line.lower():
                in_data_section = True
                cleaned_lines.append(line)
                continue

            if in_data_section and ',' in line and not line.strip().startswith('%'):
                # Remove trailing commas and whitespace
                cleaned_line = line.rstrip().rstrip(',')
                cleaned_lines.append(cleaned_line + '\n')
            else:
                cleaned_lines.append(line)

    with open(cleaned_path, 'w') as outfile:
        outfile.writelines(cleaned_lines)

    print(f"[✓] Cleaned ARFF file saved to: {cleaned_path}")

# Step 2: Convert cleaned ARFF to CSV
def convert_arff_to_csv(arff_path, csv_path):
    with open(arff_path, 'r') as f:
        dataset = arff.load(f)

    data = dataset['data']
    attributes = [attr[0] for attr in dataset['attributes']]

    df = pd.DataFrame(data, columns=attributes)
    df.to_csv(csv_path, index=False)
    print(f"[✓] CSV file saved to: {csv_path}")

# Run cleaning and conversion
if __name__ == '__main__':
    if not os.path.exists(input_arff):
        print(f"[X] File not found: {input_arff}")
    else:
        clean_arff_file(input_arff, cleaned_arff)
        convert_arff_to_csv(cleaned_arff, output_csv)


