from backend.chat import ChatRequest, answer_chat


def handler(event):
    request = ChatRequest.model_validate(event["input"])
    return answer_chat(request).model_dump()


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
