#tokenization of paras/sentcs
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
#nltk.download()
'''
paragraph = """I have three visions for India. In 3000 years of our history, people from all over 
               the world have come and invaded us, captured our lands, conquered our minds. 
               From Alexander onwards, the Greeks, the Turks, the Moguls, the Portuguese, the British,
               the French, the Dutch, all of them came and looted us, took over what was ours. 
               Yet we have not done this to any other nation. We have not conquered anyone. 
               We have not grabbed their land, their culture, 
               their history and tried to enforce our way of life on them. 
               Why? Because we respect the freedom of others.That is why my 
               first vision is that of freedom. I believe that India got its first vision of 
               this in 1857, when we started the War of Independence. It is this freedom that
               we must protect and nurture and build on. If we are not free, no one will respect us.
               My second vision for India’s development. For fifty years we have been a developing nation.
               It is time we see ourselves as a developed nation. We are among the top 5 nations of the world
               in terms of GDP. We have a 10 percent growth rate in most areas. Our poverty levels are falling.
               Our achievements are being globally recognised today. Yet we lack the self-confidence to
               see ourselves as a developed nation, self-reliant and self-assured. Isn’t this incorrect?
               I have a third vision. India must stand up to the world. Because I believe that unless India 
               stands up to the world, no one will respect us. Only strength respects strength. We must be 
               strong not only as a military power but also as an economic power. Both must go hand-in-hand. 
               My good fortune was to have worked with three great minds. Dr. Vikram Sarabhai of the Dept. of 
               space, Professor Satish Dhawan, who succeeded him and Dr. Brahm Prakash, father of nuclear material.
               I was lucky to have worked with all three of them closely and consider this the great opportunity of my life. 
               I see four milestones in my career"""'''

para = """In my career, I envision four milestones that align with the principles and goals of the NCC Special Forces. These milestones represent my commitment to the development and progress of India. My first milestone is to strengthen national security. As a member of the NCC Special Forces, my foremost vision is to contribute to the strengthening of India's national security. I aim to undergo rigorous training, enhance my physical and mental abilities, and acquire specialized skills to protect our nation from internal and external threats. It is crucial to ensure the safety and sovereignty of our country.
               My second milestone is to promote international cooperation. While emphasizing the importance of standing up to the world, I believe in the significance of fostering mutual respect and cooperation with other nations. As a member of the NCC Special Forces, I will strive to represent India positively on the global stage. Through international collaborations and partnerships, we can exchange knowledge, promote peace, and address common challenges such as terrorism, climate change, and humanitarian crises.
               My third milestone is to advance technological capabilities. In line with the contributions of Dr. Vikram Sarabhai, Professor Satish Dhawan, and Dr. Brahm Prakash, I recognize the pivotal role of technology in India's progress. I envision leveraging cutting-edge advancements in areas such as space exploration, nuclear technology, and defense systems to bolster our capabilities. By embracing innovation and research, we can stay at the forefront of technological advancements and ensure a secure and prosperous future for India.
               My fourth milestone is to inspire future generations. As a member of the NCC Special Forces, I aim to become a role model and inspire the youth of India. I envision engaging in community outreach programs, participating in educational initiatives, and sharing my experiences to encourage young minds to serve the nation. By nurturing a sense of patriotism, discipline, and dedication in the next generation, we can ensure a strong and united India for years to come.
               These milestones reflect my unwavering commitment to the ideals of the NCC Special Forces and my dedication to the growth and progress of India."""              
# Tokenizing sentences
#sentences = nltk.sent_tokenize(paragraph)
#print(sentences)
# Tokenizing words
#words = nltk.word_tokenize(paragraph)
#print(words)
#print("over")
sentncs=nltk.sent_tokenize(para)
stemmer=PorterStemmer()
for i in range(len(sentncs)):
              wrds = nltk.word_tokenize(sentncs[i])
              wrds = [stemmer.stem(wrd) for wrd in wrds if wrd not in set(stopwords.words('english'))]
              sentncs[i] = " ".join(wrds)
              print(sentncs[i])

