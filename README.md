# N-gram Language Model

## Description
This python program was written for my CMSC 414 Natural Language Processing class.
It will create an n-gram based natural language model from a raw text file or set 
of files. It will then use the model it has built to generate randomized sentences 
similar to those naturally produced by a human.

## Usage
This program must be run with command line arguments, failure to do so will result in immediate program exception.

### Arguments
Required: \
     n  | The number of words contained per ngram. \
     m  | The number of random sentences the program will generate. \
  files | A single or series of text files delimited by a space. \

### Run the program
```bash
python3 engram.py <n> <m> <files...>
```

### Examples
```bash
python3 engram.py 2 5 sample1.txt sample2.txt 

#output:
This program generates randon sentences based on a 2-gram model.
Command line settings: 2 5

<Followed by 5 randomly generated sentences>
```

