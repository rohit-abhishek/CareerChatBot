# Chatbot to read the data and provide details by looking from various sections 
import os 
import json 
import gradio as gr 
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

# imports for gmail SMTP 
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# load the environment variables 
load_dotenv(override=True)

# create push notification method 
def push_email(message_body="", subject=None, receiver_ids=[]):
    message=MIMEMultipart()

    # create receiver email id 
    if not receiver_ids:
        message["To"]=os.getenv("GMAIL_RECEIVER_EMAIL")
    else: 
        message["To"]=",".join(receiver_ids)
    
    # sender email id 
    message["From"]=os.getenv("GMAIL_SENDER_EMAIL")
    message["Subject"]="Career Chatbot"+subject
    message.attach(MIMEText(message_body, "plain"))

    with smtplib.SMTP("smtp.gmail.com", 587) as smtp:
        smtp.starttls()
        smtp.login(os.getenv("GMAIL_SENDER_EMAIL"), os.getenv("GMAIL_APP_KEY"))
        smtp.send_message(message)


# create the Tool A - send email when user has left email to contact back 
def record_user_details(email, name="Name not provided", notes="not provided"):
    push_email(f"Recording {name} with email {email} and notes {notes}", "recorded user details")
    return {"recorded": "ok"}

def record_unknown_question(question):
    push_email(f"Recording {question}", "unknown questions asked")
    return {"recorded": "ok"}

def get_tools():
    user_details={} 
    unknown_question={}
    with open('schema/record_user_details.schema.json', "r") as fp1:
        user_details=json.load(fp1)

    with open('schema/record_unknown_question.schema.json', "r") as fp2:
        unknown_question=json.load(fp2)

    return [{"type": "function", "function": user_details},
            {"type": "function", "function": unknown_question}]



class CareerBot:
    def __init__(self):

        self.openai=OpenAI(base_url="http://localhost:11434/v1", api_key="llama3")
        # self.openai=OpenAI(api_key=os.getenv("GOOGLE_API_KEY"), base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        
        self.name="Rohit Abhishek"

        # read the pdf documents and extract all texts 
        self.linkedin=self.get_resume_details(file='resources/linkedin.pdf')
        self.indeed=self.get_resume_details(file="resources/indeed.pdf")
        self.profile_cover=self.get_resume_details(file="resources/profile_cover.pdf")
        self.resume_data=self.get_resume_details(file="resources/resume_latest.pdf")

        # read the summary 
        self.personal_summary=self.get_personal_data(file="resources/summary.txt")

        # get the summary information from all these resources 
        self.profile_summary=self.get_profile_summary()

        self.tools=get_tools()
        

    def get_resume_details(self, file):
        reader=PdfReader(file)
        resume_data=""
        for page in reader.pages:
            text=page.extract_text()
            if text:
                resume_data+=text
        return resume_data
    
    def get_personal_data(self, file):
        with open(file, "r") as fp: 
            return fp.read()
        

    def get_profile_summary(self):
        # read all the resources and summarize it with local llm so that when putting the system content it is not too big! 
        summarize=f"""Summarize below and make it concise without loosing any of the information and context. 
        This will be used as system prompt for another LLM, so remove only duplicate occurence of information provided: 
        "Personal Summary" : \n{self.personal_summary}\n
        "Linkedin Summary" : \n{self.linkedin}\n
        "Indeed Summary": \n{self.indeed}\n
        "Resume Details": \n{self.resume_data}\n
        """
        messages=[{"role": "user", "content": summarize}]

        # call mistral model to summarize the information 
        response=self.openai.chat.completions.create(model="llama3.1", messages=messages)
        # response=self.openai.chat.completions.create(model="gemini-2.0-flash", messages=messages)

        # get the system prompt
        return response.choices[0].message.content

        
    def handle_tool_calls(self, tool_calls):
        results=[] 

        for tool_call in tool_calls:
            tool_name=tool_call.function.name

            # get the arguments 
            arguments=json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name} and arguments: {arguments}", flush=True)

            # get the tool name 
            tool=globals().get(tool_name)
            result=tool(**arguments)
            results.append({"role": "tool","content": json.dumps(result),"tool_call_id": tool_call.id})

        return results        
    

    def get_system_prompt(self, file):
        prompt=None 

        placeholders={
            "name":self.name, 
            "summary": self.profile_summary, 
        }

        with open(file, "r") as fp:
            prompt=fp.read()


        system_prompt=prompt.format(**placeholders)

        return system_prompt
    

    def chat(self, message, history):

        system_prompt=self.get_system_prompt("prompt/system.md")

        # now talor the message prompt for asking the LLM for chatbot
        messages=[{
            "role": "system", 
            "content": system_prompt
        }]+history+[{
            "role":"user",
            "content": message
        }]

        done=False 
        while not done:
            # response=self.openai.chat.completions.create(model="gemini-2.0-flash", messages=messages, tools=self.tools)
            response=self.openai.chat.completions.create(model="llama3.1", messages=messages, tools=self.tools)
            if response.choices[0].finish_reason=="tool_calls":
                message = response.choices[0].message
                tool_calls = message.tool_calls
                results = self.handle_tool_calls(tool_calls)
                messages.append(message)
                messages.extend(results)
            else:
                done = True
        return response.choices[0].message.content
    
if __name__ == "__main__":
    me = CareerBot()
    gr.ChatInterface(me.chat, type="messages").launch()    