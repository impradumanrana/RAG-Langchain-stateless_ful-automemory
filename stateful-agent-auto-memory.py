# Manual appending of chat history is good for Prototypes, but not good for production grade agents 
 

# langchain provides RunablewithMessageHistory to automatically. 
# - loads the previous messages from the conversation. 
# - Append the current query and response to hte conversation.


from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory



# Fake Orders DB 


ORDERS = {
    "ORD-101": {
        "status": "cancelled",
        "city": "Mumbai",
        "amount": 1500,
        "delivery_days": 0
    },
    "ORD-102": {
        "status": "delivered",
        "city": "Delhi",
        "amount": 2499,
        "delivery_days": 3
    },
    "ORD-103": {
        "status": "processing",
        "city": "Bengaluru",
        "amount": 899,
        "delivery_days": 0
    },
    "ORD-104": {
        "status": "shipped",
        "city": "Pune",
        "amount": 3200,
        "delivery_days": 2
    },
    "ORD-105": {
        "status": "delivered",
        "city": "Hyderabad",
        "amount": 1750,
        "delivery_days": 5
    },
    "ORD-106": {
        "status": "cancelled",
        "city": "Chennai",
        "amount": 999,
        "delivery_days": 0
    },
    "ORD-107": {
        "status": "delivered",
        "city": "Kolkata",
        "amount": 4500,
        "delivery_days": 4
    },
    "ORD-108": {
        "status": "shipped",
        "city": "Ahmedabad",
        "amount": 1299,
        "delivery_days": 1
    },
    "ORD-109": {
        "status": "processing",
        "city": "Jaipur",
        "amount": 2100,
        "delivery_days": 0
    },
    "ORD-110": {
        "status": "delivered",
        "city": "Lucknow",
        "amount": 799,
        "delivery_days": 6
    },
    "ORD-111": {
        "status": "returned",
        "city": "Mumbai",
        "amount": 1899,
        "delivery_days": 4
    },
    "ORD-112": {
        "status": "delivered",
        "city": "Surat",
        "amount": 2750,
        "delivery_days": 2
    },
    "ORD-113": {
        "status": "cancelled",
        "city": "Indore",
        "amount": 1100,
        "delivery_days": 0
    },
    "ORD-114": {
        "status": "shipped",
        "city": "Kochi",
        "amount": 3599,
        "delivery_days": 3
    },
    "ORD-115": {
        "status": "delivered",
        "city": "Chandigarh",
        "amount": 1499,
        "delivery_days": 5
    },
    "ORD-116": {
        "status": "processing",
        "city": "Nagpur",
        "amount": 950,
        "delivery_days": 0
    },
    "ORD-117": {
        "status": "delivered",
        "city": "Bhopal",
        "amount": 4200,
        "delivery_days": 7
    },
    "ORD-118": {
        "status": "returned",
        "city": "Patna",
        "amount": 1600,
        "delivery_days": 3
    },
    "ORD-119": {
        "status": "shipped",
        "city": "Noida",
        "amount": 2300,
        "delivery_days": 2
    },
    "ORD-120": {
        "status": "delivered",
        "city": "Gurugram",
        "amount": 5200,
        "delivery_days": 1
    }
}


@tool
def get_order_status(order_id: str)->str:
     """
     Returns the order status from the database for the order id provided byt the user.
     
     Use this tool when user ask for the order status for the given order id.
     """
     
     order = ORDERS.get(order_id)
     
     if not order: 
         return "Order with {order_id} not found in the DB"
    
     return f"Order Status: {order['status']}"
     
     
llm = ChatOpenAI(
    model="gpt-5.2",
    temperature=0,   
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
    """
    You are a helpful customer support agent.
    
Rules:
- If the user gives an order id, keep a note of it.
- If the user asks a query like "track the order" or "where is the order", use the order id from the input.
- Use tools when order status is required.
- If no order id is available, politely ask the user for the order id.
    """),
    
    # THe previous conversation messages () HUman 
    MessagesPlaceholder(variable_name="chat_history", optional=True),  
    
    ("human","{input}"),
    
    MessagesPlaceholder(variable_name="agent_scratchpad")
    
])


tools=[get_order_status]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executer = AgentExecutor(
    agent=agent,
    tools=tools,
    return_intermediate_steps=True,
    verbose=True
)


store={}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """
    Returns the Chat history for the given session_id or conversation_id.
    """
    
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
        
    return store[session_id]


agent_with_memory = RunnableWithMessageHistory(
    agent_executer,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="output"
)

def ask_agent(user_query: str, session_id: str):
    response = agent_with_memory.invoke(
        {"input": user_query},
        config={
            "configurable": {
                             "session_id": session_id
                             }
        }
    )
    
    return response['output']

session_id='user-101'

print("Turn-1")
user_query="My user id is ORD-112"
print("user_query", user_query)
print("Ask Agent", ask_agent(user_query, session_id));


print("-------------------------------------------------")

print("Turn-2")
user_query="Track IT"
print("user_query", user_query)
print("Ask Agent", ask_agent(user_query, session_id));



print("-----------------------NEW USER ID--------------------------")

session_id= 'user-102'

print("Turn-1 for new user")
user_query="Track it now"
print("user_query", user_query)
print("Ask Agent", ask_agent(user_query, session_id));
