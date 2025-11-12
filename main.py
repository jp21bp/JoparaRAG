###### RAG Tool for Jopara
    # This file will complexify a RAG tool for Jopara usage
    # It will retrieve files from a set of pdfs/docs that match
            # a specific user Q
    # Hopefully it'll increase engagement
    # It will also explore other aspects of objects that pop up
##### Assumptions:
    # Only English and Spanish queries will be made
        # Unfortunately this excludes Guarani
        # This is only a prototype
    # I do not need separate RAG tools for diff. languages
        # I only need an embedding model that is multilingual
        # The query also needs to be translated to the doc's lang.
        # See Q1 below
##### Gameplan:
    # There will be 3 chains in this project:
        # Detector chain, spanish chain, english chain
    # Detector chain:
        # This chain will work directly with user input
        # It will detect the query langauge AND translate it
            # Recall: assuming that we only work with ES and EN
    # Spanish chain:
        # Will have a Spanish RAG
        # Spanish RAG will be used to retrieve spanish documents
    # English chain:
        # Will have an English RAG
        # Will be used to retrieve english docs
##### Pseudo diagram
    # UserQ -> Detect_chain -> Router [(-> SpanishChain)(->EnglishChain)]
##### Pseudo code:
    # detection_chain.invoke(user)
    # if(origina==Es): spanish_route
    # elif(original==EN): enlgish_route
    # else: Uknown
    # print(spanish_result, english_result)
##### Questions:
    # Do I need seperate RAG tools for english and spanish chain?
        # Search says no, but best to use multilingual embedder
            # EX: jina-embeddings-v2-base-es
        # Also says query must be translated into language of 
                # the underlying document collection



##### General setup
#### Importing libraries
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain.messages import AnyMessage, HumanMessage,\
#     ToolMessage, AIMessage
from pydantic import BaseModel, Field #, field_validator
from langchain_core.prompts.chat import ChatPromptTemplate
# from langchain_core.output_parsers.json import JsonOutputParser
from langchain_community.embeddings import JinaEmbeddings
from langchain_community.document_loaders import PyPDFLoader,\
    Docx2txtLoader, UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.runnables.base import RunnableMap
from langchain_core.output_parsers.string import StrOutputParser


#### Importing utilities
import sys
sys.path.insert(0, "/home/jp/Documents")

import utilities



#### Setting up environment
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
jina_api_key = os.getenv("JINA_API_KEY")


#### Setting up LLM
llm = ChatGoogleGenerativeAI(
    api_key=google_api_key,
    model="gemini-2.0-flash",
    # max_tokens=128
)

#### Investigating Google LLM API
### Details of "ChatGoogleGenerativeAI"
    # Sites: 
        # https://github.com/langchain-ai/langchain-google/blob/main/libs/genai/langchain_google_genai/chat_models.py
        # https://github.com/langchain-ai/langchain-google/blob/main/libs/genai/langchain_google_genai/llms.py
        # https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai

# utilities.multi_analysis(llm, ChatGoogleGenerativeAI)

#### Checking that Google LLM API works corectly
# msgs = []
# msgs. append(HumanMessage(
#     content=[{
#         "type": "text",
#         "text": "Hello!"
#     }]
# ))
# result = llm.invoke(msgs)
# print(result)






























##### Creating first chain - Detector chain
#### Setup prompt
SYST_PROMPT = """
    You are an expert linguist with a focus on English and Spanish.
    You will mostly be working with English and Spanish language.
    Your role is to detect to user's input language and then 
    translate it to the opposite language. The detected language
    will be marked with the ISO international language format. 
    Make sure to also keep a copy of the original user query.
    
    Below are a few examples of the task:
    <Examples>
    User input: "Cuales son documentos relevantes a communidad?"
    Language: ES
    Original: "Cuales son documentos relevantes a communidad?"
    Traslation: "What are the documentes relevent to community?"

    User input: "Can you show me presentations on classroom management?"
    Language: EN
    Original: "Can you show me presentations on classroom management?"
    Translation: "Me puedes ensenar presentaciones en gestion de aula?"
    </Examples>
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYST_PROMPT),
    ("user", "This is the user's query: {query}")
])



#### Setting up Pydantic model
class Translator(BaseModel):
    """
    Will detect input language and hold its translation.
    The only languages being worked with: English and Spanish.
    ISO language acronym will be used for languages.    
    """
    language: str = Field(...,
        description="Detected language in ISO format"
    )

    original: str = Field(...,
        description="User's original query"                      
    )
    translation: str = Field(...,
        description="LLM's translation of the input language"
    )

    # @field_validator('language')
    # def iso_format(cls, language):
    #     import re
    #     pattern = r"^E[NS]{1}$"
    #         #Regex explaination:
    #             # "^" = Start of string
    #             # "$" = End of string
    #             # "[NS]" = Either "N" or "S"
    #             # "{1}" = Only ONE
    #     if not re.match(pattern, language):
    #         raise ValueError("Invalid ISO for input query")
        #Note:
        # Field validator assumes that input only in ES or EN
        # If someone wants to use another language, this pydantic
                # model will force LLM to choose either "ES" or 
                # "EN" for that input, even though it's neither
        # Thus, it'll be better if we handle diff. languages in
                # a conditional, such that only EN and ES are 
                # processed while other languages send a retry
                # message to users
        # if ES: ..., elif EN:...., else: "try again with ES or EN"

#### Setting up model
detection_model = llm.with_structured_output(Translator)

#### SEtup first chain
detector_chain = prompt | detection_model 
# | JsonOutputParser()
    # Does NOT work bc output of model is a dict
    # Specifically, it's a pydantic model
    # But we can work with that directly instead

#### Invoke first chain
# detector_result = detector_chain.invoke({
#     "query": "Dame 3 grafos del nivel de pobreza"
# })

#### Analyze the first chain's results
#print(detector_result)  
    # This is the "Translaor" pydantic model as output
    # To extract results use dot notation
        # lang = detector_result.language
#print('\n\n\n')
#utilities.multi_analysis(detector_result, "Detector chain results")





















##### Creating RAG tool
#### Creating Jina Embedding Model
embedding_model = JinaEmbeddings(
    api_token=jina_api_key,
    model="jina-embeddings-v2-base-es"
)

#### Investigating Jina Embedding model API
# utilities.multi_analysis(embedding_model, "Jina Embeddings API")

#### Using a vstore - steps:
    # 1. Load the docs
    # 2. Split text into chunks
    # 3. Create a vstore
    # 4. Setup retriever
    # 5. (Optional) Query the vstore

#### Loading Jopara docs
jopara_docs_path = "/home/jp/Documents/ComplexifyAgents/LangGraph/Course1_6/JoparaRAG/JoparaDocs"
### Create fcn to load and split docs
    # Fcn is needed bc it'll only run IF there isn't a 
            # persistent chroma db already
def load_and_split(file_path: str):
    docs = []
    count = 0
    ## Load the docs
    for file in os.listdir(file_path):
        if file.endswith(".pdf"):
            count = count + 1
            pdf_path = os.path.join(file_path, file)
            loader = PyPDFLoader(pdf_path)
            docs.extend(loader.load())
            # print(f"File:{file}")
            # print('PDF')
            # print(docs)
            # print('\n\n')
        elif file.endswith(".docx") or file.endswith(".doc"):
            count = count + 1
            docx_path = os.path.join(file_path, file)
            loader = Docx2txtLoader(docx_path)
            docs.extend(loader.load())
            # print(f"File:{file}")
            # print('DOCX')
            # print(docs)
            # print('\n\n')
        elif file.endswith(".pptx") or file.endswith(".ppt"):
            count = count + 1
            pptx_path = os.path.join(file_path, file)
            loader = UnstructuredPowerPointLoader(pptx_path)
            docs.extend(loader.load())
            # print(f"File:{file}")
            # print('PPTX')
            # print(docs)
            # print('\n\n')
        else:
            print("Uknown document type, skipping")
            continue

    print(f"Final count: {count}")
    print(len(docs))

    ## Splitting text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=530, chunk_overlap=0)
    chunked_docs = text_splitter.split_documents(docs)

    print(len(chunked_docs))
    return chunked_docs


#### Creating the vector store
directory = "JoparaIndexStore"
directory = os.path.join(jopara_docs_path, directory)
if not os.path.isdir(directory):
    # Checks if the directory exists
    os.mkdir(directory)
if not os.listdir(directory):
    # Checks is dir is empty or not
    # This path is that dir is empty
    chunked_docs = load_and_split(jopara_docs_path)
        # Run the loader and splitter
    vstore = Chroma.from_documents(
        chunked_docs, embedding_model,
        persist_directory=directory
    )
        # Store indexes in disk
else: 
    # This path means dir is not empty
    vstore = Chroma(
        persist_directory=directory, 
        embedding_function=embedding_model
    )
        # Load indexes from non-empty dir

# print(vstore)

#### Analyzing chroma db vectorstore
# utilities.multi_analysis(vstore, "Chroma DB Vectorstore")

# chroma_total = vstore.get(include=['documents'])
# docs_dict = chroma_total['documents']
# print(docs_dict)
# print(len(docs_dict))
# print(docs_dict[0])

# result_list = vstore.similarity_search("Differences and similarities in identities")
# for result in result_list:
#     print(result)
#     print('\n\n')


#### Setting up retriever
retriever = vstore.as_retriever(
    search_type="similarity",
        #Literal["similarity", "mmr", "similarity_score_threshold"]
    search_kwargs={"k": 5}
        #Number of documents to return
)



















##### Creating Spanish chain
#### Creating RunnableMAP
inputs = RunnableMap({
    "context": lambda x: retriever.invoke(x["query"]),
    "query": lambda x: x["query"]
})

### Checking the RunnableMap
# inputs.invoke('Diferencias y similaridades de identidades')

#### Creating prompt
SYST_PROMPT = """
    Eres un experto en temas de diversidad e inclusion. 
    Tu rol is ayudar al usuario con cualquier pregunta que tenga.
    El usuario dara contexto de informacion relevante a la pregunta.
    Usa ese contexto para responder a la pregunta.
"""

USER_PROMPT = """
    La informacion relevante es lo siguiente:
    {context}.
    La pregunta que tengo es:
    {query}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYST_PROMPT),
    ("user", USER_PROMPT)
])

#### Creating model
spanish_model = llm

#### Creating output parser
output = StrOutputParser()

#### Creating chain
spanish_chain = inputs | prompt | spanish_model | output





















##### Creating English chain
#### Creating RunnableMAP
inputs = RunnableMap({
    "context": lambda x: retriever.invoke(x["query"]),
    "query": lambda x: x["query"]
})

### Checking the RunnableMap
# inputs.invoke('Diferencias y similaridades de identidades')

#### Creating prompt
SYST_PROMPT = """
    You are an expert in ICDEIA topics. Your role is to help
    the user with any query they have. They will provide contextual
    information to answer the question with. 
"""

USER_PROMPT = """
    The relevant information is:
    {context}.
    The query is:
    {query}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYST_PROMPT),
    ("user", USER_PROMPT)
])

#### Creating model
english_model = llm

#### Creating output parser
output = StrOutputParser()

#### Creating chain
english_chain = inputs | prompt | english_model | output






##### Setup conditional routing
def router(language:str, original: str, translation: str):
    if language == "ES":
        print("Spanish route")
        spanish_result = spanish_chain.invoke({
            "query": original
        })
        english_result = english_chain.invoke({
            "query": translation
        })
        print(f"Su resultados:\n{spanish_result}\n\n")
        print(f"Your results:\n{english_result}\n\n")
    elif language == "EN":
        print("English route")
        spanish_result = spanish_chain.invoke({
            "query": translation
        })
        english_result = english_chain.invoke({
            "query": original
        })
        print(f"Your results:\n{english_result}\n\n")
        print(f"Su resultados:\n{spanish_result}\n\n")
    else:
        print("Sorry, try again with English or Spanish query")
        print("Disculpa, intente otra vez con pregunta en Espanol o Ingles")




























##### Main pipeline
    # Putting it all together
def main_pipeline(user_query: str):
    detector_result = detector_chain.invoke({
        "query": user_query
    })
    print(f"Resultado:\n{detector_result}\n\n")
    lenguaje = detector_result.language
    original = detector_result.original
    translation = detector_result.translation
    # print(f"Lenguaje: {lenguaje}")
    # print(f"Tipo: {type(lenguaje)}\n\n")
    # print(f"Original: {original}")
    # print(f"Tipo: {type(original)}\n\n")
    # print(f"Translation: {translation}")
    # print(f"Tipo: {type(translation)}")
    router(lenguaje, original, translation)









def main():
    
    print("Bienvenidos al RAG de Jopara!")
    print("Welcome to Jopara's RAG!\n\n")
    while True:
        user_input_str = "Haga una pregunta relacionada a Jopara,\n"\
            "Ask a question related to Jopara,\n"\
            "Pregunta/question: "
        user_input = input(user_input_str)
        print('\n\n')
        main_pipeline(user_input)
        another_str = "\nOtra pregunta? Another query?\n"\
            "(si/yes/no): "
        another = input(another_str)
        print('\n\n')
        if another.startswith("n"): break
    print("End of Execution")


if __name__ == "__main__":
    main()
