import csv

# Input and output file names
input_file = "data.csv"          # your original file
output_file = "data_clean.csv"   # new cleaned file

with open(input_file, "r", encoding="utf-8") as infile, open(output_file, "w", newline="", encoding="utf-8") as outfile:
    reader = csv.reader(infile)
    writer = csv.writer(outfile)
    
    for row in reader:
        # Take the first column (compound name)
        compound_name = row[0].strip()
        
        # If it's not already inside quotes, add them
        if not (compound_name.startswith('"') and compound_name.endswith('"')):
            row[0] = f'"{compound_name}"'
        
        # Write the cleaned row
        writer.writerow(row)

print("Cleaning complete! The new file is saved as data_clean.csv")
