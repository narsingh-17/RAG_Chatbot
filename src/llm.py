from openai import OpenAI

client = OpenAI()

def generate_answer(question, context):
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=f"""
        Answer the question using only the context below.
        If the answer is not present in the context, say:
        "I could not find this information in the document."

        Context:
        {context}

        Question:
        {question}
        """
    )

    return response.output_text