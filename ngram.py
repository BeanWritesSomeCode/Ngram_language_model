import sys
import time
import re
import random
from collections import defaultdict

""" 
    Author: Benjamin Johnson | CMSC 437 | Due 2/23/26

    This program will build an n-gram NLP model from raw text file input and generate a number of random sentences
    based on the model it creates.
   
   <+=======================================================================+>
    
    Usage:
      
    This program expects 3 inputs:
    
      n   | Number of words per ngram, otherwise known as the n in n-gram
      m   | Number of sentences to be generated
    files | Filepaths to the text files used to generate the model
    
    Usage Examples:
    
    [ngram.py 2 10 words.txt morewords.txt]
    Out: 
        This program generates random sentences based on a 2-gram model.
        Command line settings: 2 10
        
        <Followed by 10 random sentences>
        
    [ngram.py 3 5 words.txt morewords.txt]
    Out:
        This program generates random sentences based on a 3-gram model.
        Command line settings: 3 5
        
        <Followed by 5 random sentences>
        
    <+=======================================================================+>
    
    Algorithm:
    
    The program begins by reading in and doing a quick cleanup of each text file
    This step will result in a list containing every sentence from the inputs:
    
        FOR-EACH file
            read the entire file
            convert everything to lowercase and remove newlines
            create a list of sentences using regex
            add all the sentences to the corpus
        END
            
    The next step the program executes is "engramify-ing" each sentence it just added to the corpus
    This step will result in a list containing tuples of n-length for each n-gram:
    
        IF the corpus is empty or undefined
            cancel
        FI
        
        FOR-EACH sentence
            create a list of words using regex
            IF (LEN(sentence) < n)
                skip
            FI
            add every n-length group of words to list of n-grams using a sliding window
        END
            
    The program then calculates the raw and relative frequencies of each ngram
    This will result in a 2D array of dimensions (x: first (n-1) words per ngram, y: last word per ngram):
    
        Raw Frequencies:
        FOR-EACH engram
            a = first n-1 words as a ',' seperated string | Ex: ('brown', 'fox', 'jumps') -> "brown,fox"
            b = last word | Ex: ('brown', 'fox', 'jumps') -> "jumps"
            IF a is not a row in table
                add an entry for a
            FI
            IF b is not a column in row[a]
                add an entry for b
                set it to 1
            ELSE
                increment column b of row a by 1
            FI
        END
            
        Relative Frequencies:
        FOR-EACH row in raw frequency table | the 'given' - 'a'
            FOR-EACH column in raw frequency table | the word we're interested in - 'b'
                calculate probability of b given a
                add it to the table
        END
            
        
    The calculation of probability is done as follows:
        RETURN (number of times b appeared after a DIVIDED-BY frequency of a
        END
        
    At this point the program has everything it needs to randomly generate sentences.
    The sentence generation has two main branches and works as follows:
        start_keys = list of all ngrams starting with '<START>'
        
        IF n < 2
            LOOP m TIMES
                sentence =  empty list to hold chosen words
                pick a random key from start_keys and add the corresponding ngram to the sentence
                LOOP WHILE terminating punctuation is not in the sentence
                    last_few_words = grab the last n-1 words in the sentence
                    get the prababilities of different words appearing after last_few_words
                    choose a new word from these probabilities
                    add it to the sentence
                END-LOOP
                remove start tag and fix punctuation
                PRINT sentence
            END-LOOP
        FI
        IF n == 2
            LOOP m TIMES
                sentence = ['<START>']
                get probabilities of different words appearing after '<START>'
                add first word to sentence by randomly picking a word from one of the probability distributions we just got
                add this to the sentence
                LOOP WHILE terminating punctuation is not in the sentence
                    prev = last word in the sentence
                    get probabilities of different words appearing after last word
                    choose a new word from these probabilities
                    add it to the sentence
                END-LOOP
                remove start tag and fix punctuation
                PRINT sentence
            END-LOOP
        FI
        
    Finally, the next word to append to a random sentence is chosen by the following logic:
    IF starting sentence
        magic_number = random number between 0.0 and 1.0
        create a linear distribution from 0.0 to 1.0 from the probability distribution passed to this function
        RETURN whichever word in this distribution is chosen based on where magic_number lands in this range
    FI
    top_5 = an empty list
    sorted = all words in the given probability distribution sorted by their probabilities in descending order
    FOR-EACH word in sorted
        IF we still have words left to add
            add word to top_5
        ELSE
            do nothing
        FI
    END-LOOP
    RETURN a random choice from top_5
                
"""

def choose_next_word(options, start = False):
    """
    Choose the next word for the sentence
    :param options: Dict | A dictionary containing the probability distribution of possible next words
    :param start: Boolean | Whether logic should be triggered for starting a sentence
    :return: str | The next word in the sentence
    """
    # Choose randomly if first word

    # Choose the first word/engram completely at random as repetition is not a factor
    if start:

        # Pick a random number
        magic_number = random.random()
        #                                                                  w1  w2  w3    w4 ... wn
        # Create a range from 0.0 -> 1.0 from the probability distribution. |---x---x-----x------|
        prev_freq = 0.0
        for key, value in options.items():
            options[key] = value + prev_freq
            prev_freq = options[key]

        # Pick word corresponding to where the magic number lands.
        for key, value in options.items():
            if magic_number <= value:
                return key
        return None

    # Choose randomly between top 1-5 most probable words.
    # Lack of volume/variation in training data can cause same word sequences to be chosen repeatedly otherwise.
    else:
        top_5 = []
        options_sorted = [x[0] for x in sorted(options.items(), key=lambda x: x[1], reverse=True)]

        # Add top-5 candidates from sorted list, stop early if ran out of candidates.
        for i in range(len(options_sorted)):
            if i == 4 or i > len(options_sorted) - 1:
                break
            top_5.append(options_sorted[i])

        # Randomly return one of the top-5 (or less)
        return random.choice(top_5)

class Ngram:
    """
    Wrapper class for ngram data and logic
    """

    def __init__(self, n: int, m: int):
        """
        Initialize the ngram object
        :param n: int | Number of words per ngram
        :param m: int | Number of sentences to be generated
        """

        # Can't do that, you silly goose
        if n <= 1:
            raise ValueError("Number of ngrams must be greater than 1")

        self.n = int(n)
        self.m = int(m)
        self.corpus = []
        self.ngrams = []
        self.raw_freq_table = defaultdict(lambda: defaultdict(int))
        self.rel_freq_table = defaultdict(lambda: defaultdict(float))
        self.wordcount = 0
        self.counts = defaultdict(int)

    def ingest(self, fs):
        """
        Read in raw training text
        :param fs: list(string) | File path
        """

        # Ingest each file
        for f in fs:
            with open(f, 'r') as infile:

                # Read entire contents of file
                text = infile.read()

                # Remove any newlines
                text = text.lower().replace('\n', ' ')

                # Create list of sentences ie: <START>(not_punct)(punct)
                sentences = re.findall("([^.?!]+[.?!])", text)
                self.corpus.extend(sentences)

    def ngramify(self):
        """
        Create n-grams out of the text read in
        :return:
        """
        if not self.corpus:
            print("No text has been ingested and/or corpus is empty")
            return

        # Generate n-grams for each sentence in the corpus
        for sentence in self.corpus:

            # Use regex to tokenize words and punctuation
            words = re.findall("([\\w\']+|[,.!?])", sentence)

            # Increment wordcount
            self.wordcount += len(words)

            # Don't create an n-gram if num tokens < n
            if len(words) >= self.n:

                # Add a start token to sentence
                words.insert(0, '<START>')

                # for word in words:
                #     self.counts[word] += 1

                # Create n-grams
                i = self.n
                while i <= len(words):
                    ng = tuple(words[i-self.n:i])
                    self.counts[','.join(ng[:self.n-1])] += 1
                    self.ngrams.append(ng)
                    i += 1

    def calc_raw_freq(self):
        """
        Calculate the raw frequency of the ngrams
        :return:
        """

        # For each n-gram
        for ng in self.ngrams:

            # First n-1 tokens in n-gram | Key or 'given'
            a = ','.join(ng[:self.n-1])

            # Nth token in n-gram | Value or 'word of interest"
            b = ng[self.n-1]

            # Increment number of occurrences for cell "b given a" in the table
            self.raw_freq_table[a][b] += 1

    def conditional_prob(self, word, prev):
        """
        Calculate the conditional probability of word from previous ngram (n-1) word(s)
        :param word: The word we are interested in knowing the probability of
        :param prev: The previous/given word(s)
        :return: float | The probability of word appearing given prev word(s)
        """


        # P(word|prev) = raw_freq[prev][word] / count[prev]
        return self.raw_freq_table[prev][word] / self.counts[prev]

    def calc_rel_freq(self):
        """
        Calculate the relative frequency of the ngrams
        :return:
        """

        # Iterate over raw_freq rows | each first (n-1) word(s) per n-gram
        for prev in self.raw_freq_table:

            # Iterate over raw_freq cols | the num occurrences of each next word given the previous
            for word in self.raw_freq_table[prev]:

                # Calculate the conditional probability of word appearing given prev
                rel_freq = self.conditional_prob(word, prev)

                # Add it to the table
                self.rel_freq_table[prev][word] = rel_freq

    def generate_sentences(self):
        """
        Generate m random sentences from the n-grams
        :return:
        """

        # Get all ngrams containing <START>
        start_keys = [key for key in self.rel_freq_table.keys() if '<START>' in key]

        # Case: Probability of each new word depends on more than one previous word
        prev = ''
        if self.n > 2:

            # Generate m sentences
            for _ in range(self.m):
                sentence = []
                start_key = random.choice(start_keys)

                # Start with entire n-gram so that sentence has enough words to start generating
                sentence.extend(start_key.split(','))

                # There should be two words in sentence on first run of loop
                while not ('.' in sentence or '!' in sentence or '?' in sentence):
                    prev = sentence[-(self.n-1):]
                    key = ','.join(prev)
                    ops = self.rel_freq_table[key]
                    sentence.append(choose_next_word(ops))

                # Remove <START> tag
                sentence.pop(0)
                punct = sentence.pop(-1)
                sentence[-1] = sentence[-1] + punct
                print(' '.join(sentence))

        # Case: Probability of each new word depends only on previous word
        elif self.n == 2:
            for _ in range(self.m):
                sentence = ['<START>']
                start_ngram_freqs = self.rel_freq_table[random.choice(start_keys)]
                sentence.append(choose_next_word(start_ngram_freqs, start=True))
                # print(sentence)

                # There should be two words in sentence at first run of loop
                while not ('.' in sentence or '!' in sentence or '?' in sentence):
                    prev = sentence[-(self.n-1):]
                    key = ','.join(prev)
                    ops = self.rel_freq_table[prev[0]]
                    sentence.append(choose_next_word(ops))

                # Remove <START> tag
                sentence.pop(0)
                punct = sentence.pop(-1)
                sentence[-1] = sentence[-1] + punct
                print(re.sub(r'(\w)\s,',r'\1,', ' '.join(sentence)))

if __name__ == '__main__':

    # Get args
    n, m, files = sys.argv[1], sys.argv[2], sys.argv[3:]

    # Start execution timer
    start_time = time.perf_counter()

    # Output an informative message
    print(f'\nThis program generates random sentences based on a {n}-gram model.')
    print(f'Command line settings: ngram.py {n} {m}')

    # Build ngram model
    ngram = Ngram(n, m)
    ngram.ingest(files)
    ngram.ngramify()
    ngram.calc_raw_freq()
    ngram.calc_rel_freq()
    ngram.generate_sentences()

    """ ======= DEBUG SECTION ======= """
    # print(f'Word count (tokens): {ngram.wordcount}')
    """ ===== END DEBUG SECTION ====="""

    # End execution timer
    end_time = time.perf_counter()

    # Get delta T >>> Print
    elapsed_time = end_time - start_time

    ''' Uncomment for elapsed time'''
    # print(f'Execution time: {elapsed_time} seconds')

