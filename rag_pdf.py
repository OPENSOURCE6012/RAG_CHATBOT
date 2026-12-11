from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import streamlit as st 
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.messages import AIMessage , HumanMessage , SystemMessage
from langchain_classic.chains import create_retrieval_chain , create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import tempfile


load_dotenv()
st.title('Banty AI Application')
api_key=st.text_input('Enter the api key' , type='password')

if api_key:
    llm=ChatGroq(model="openai/gpt-oss-20b",groq_api_key=api_key)
    session_id=st.text_input('Please Enter The Session_id')
    

    if 'store' not in st.session_state:
        st.session_state.store={}
    if "documents" not in st.session_state:
        st.session_state.documents = None

    if "loaded_file_name" not in st.session_state:
       st.session_state.loaded_file_name = None    
    uploaded_file=st.file_uploader('upload your PDF:',type='pdf')
    if uploaded_file is not None:
            #temp_pdf='./temporary.pdf'
            #with open(temp_pdf,'wb') as f:
             #   f.write(uploaded_file.getvalue())

        if st.session_state.loaded_file_name != uploaded_file.name:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
               tmp.write(uploaded_file.getvalue())
               temp_pdf_path = tmp.name

            loader=PyPDFLoader(temp_pdf_path)  
            documents=loader.load() 
            splitter=RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=200) 
            splits=splitter.split_documents(documents)
            embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector=FAISS.from_documents(splits,embedding)
            retriever=vector.as_retriever()

            contextualize_system_prompt='''given a chat history and the latest user question ,reformulate the question to make it standalone.do not answer,only rephrases'''
            contextualize_prompt=ChatPromptTemplate.from_messages([
                ('system',contextualize_system_prompt),
                MessagesPlaceholder('chat_history'),
                ('human','{input}')
            ])
            history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_prompt)

            system_prompt='''you are an helpful AI assistance.
            for question answering,
            answer from the provided context only. if unsure, say i dont know the context {context}'''
            qa_prompt=ChatPromptTemplate.from_messages([
                ('system',system_prompt),
                MessagesPlaceholder('chat_history'),
                ('human','{input}')
            ])
            document_chain=create_stuff_documents_chain(llm, qa_prompt)
            retriever_chain=create_retrieval_chain(history_aware_retriever,document_chain)

            def get_session_history(session_id):
                if session_id not in st.session_state.store:
                    st.session_state[session_id]=ChatMessageHistory()
                    return st.session_state.store[session_id]

            def get_session_history(session_id: str):
                if "store" not in st.session_state:
                 st.session_state.store = {}
                return st.session_state.store.setdefault(session_id, ChatMessageHistory())    

            conversational_rag_chain=RunnableWithMessageHistory(
                retriever_chain,
                get_session_history,
                input_messages_key='input',
                history_messages_key='chat_history',
                output_messages_key='answer'
            )  

            user_input=st.text_input('ask the question about the pdf')  
            if user_input:
               session_history= get_session_history(session_id)
               response=conversational_rag_chain.invoke({'input':user_input},
                config={'configurable':{'session_id':session_id}})

               st.subheader('Assistance Answer:')
               st.write(response['answer'])


               with st.expander('Chat History'):
                   st.write(session_history.messages)
               

else:
    st.warning('please enter your api key')





