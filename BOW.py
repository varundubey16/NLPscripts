import re
from nltk.corpus import stopwords
from nltk.stem.porter import PortStemmer
from nltk.stem import WordNetLemmatizer

ps = PortStemmer()
wordnet = WordNetLemmatizer()
sentences = nltk.sent_tokenize(paragraph)
corpus = []

for i in range(len(sentences)):
              review = re.sub('[a-zA-Z]')
