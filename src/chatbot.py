
from search import search_chunks

def chatbot():
    print("=" * 50)
    print("       LOCAL PDF RAG CHATBOT")
    print("=" * 50)
    print("Ask questions about your PDF.")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        if not question:
            continue

        results = search_chunks(question, top_k=2)

        if not results:
            print("Chatbot: I could not find relevant information in the PDF.")
            continue

        print("\nChatbot:")
        for result in results:
            print(f"\n[Relevance: {result['score']}]")
            print(result["text"])


if __name__ == "__main__":
    chatbot()
