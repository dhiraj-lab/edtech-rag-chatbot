def handle_query(agent, query: str):
    result = agent.invoke(query)
    return {"answer": result.content}


