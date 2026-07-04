from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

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
    
    
    - If the user gives an order ID, remember it as the active order.
    - For follow-up questions, use the active order ID automatically.
    - Use the order database only; never make up order details.
    - If no order ID is available, politely ask the user to share it. 
    - Keep responses short, clear, and friendly.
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


def ask_agent(user_query: str):
    response = agent_executer.invoke(
        {
            "input": user_query,
            "chat_history": []
        }
    )
    return response



print("Turn-1")
user_query = "My order ID is: ORD-117"

print(ask_agent(
    user_query
))


print("------------------------------")

print("Turn-2")
user_query = "track it ORD-117"
print(ask_agent(
    user_query
))
