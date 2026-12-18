from app import train, classify

model = train()
assert classify(model, "Claim free lottery cash now") == "Likely spam"
assert classify(model, "Tomorrow morning team meeting") == "Likely legitimate"
assert classify(model, "12345") == "Unknown"
