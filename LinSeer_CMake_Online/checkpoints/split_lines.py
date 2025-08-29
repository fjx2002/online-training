import argparse

def split_number_lines(input_file, output_file, max_length=1024):
    with open(input_file, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    
    output_lines = []

    for line in lines:
        if line.startswith('#Parameter#'):
            output_lines.append(line)
        else:
            numbers = line.split()
            current_line = []
            current_length = 0
            for num in numbers:
                num_length = len(num) + 1  # Including space
                if current_length + num_length > max_length:
                    output_lines.append(' '.join(current_line) + '\n')
                    current_line = [num]
                    current_length = num_length
                else:
                    current_line.append(num)
                    current_length += num_length
            
            if current_line:
                output_lines.append(' '.join(current_line) + '\n')
    
    with open(output_file, 'w', encoding='utf-8') as file:
        file.writelines(output_lines)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process and split number lines from a file.')
    parser.add_argument('input_file', help='Path to the input file.')
    parser.add_argument('output_file', help='Path to the output file.')
    
    args = parser.parse_args()
    
    split_number_lines(args.input_file, args.output_file)
