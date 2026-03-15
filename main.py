import spacy
from spacy.training.example import Example
from train_data import TRAIN_DATA
import random

def remove_overlapping_entities(entities):
    entities = sorted(entities, key=lambda x: (x[0], x[1]))
    cleaned = []
    prev_start, prev_end = -1, -1
    for start, end, label in entities:
        if start < prev_end:
            continue
        cleaned.append((start, end, label))
        prev_start, prev_end = start, end
    return cleaned

cleaned_data = []
for text, ann in TRAIN_DATA:
    ents = remove_overlapping_entities(ann["entities"])
    cleaned_data.append((text, {"entities": ents}))

nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")
ner.add_label("SKILL")

def get_examples():
    examples = []
    for text, ann in cleaned_data:
        doc = nlp.make_doc(text)
        examples.append(Example.from_dict(doc, ann))
    return examples

nlp.initialize(get_examples=get_examples)

epochs = 15
for epoch in range(epochs):
    random.shuffle(cleaned_data)
    losses = {}
    for text, ann in cleaned_data:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, ann)
        nlp.update([example], losses=losses)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {losses}")

output_dir = "skill_model"
nlp.to_disk(output_dir)
print("Model saved to:", output_dir)

test_text = """
We are looking for someone skilled in Ruby, Dart and Deep Learning.
The candidate must know Python and AWS.
Hands-on experience in Data Analysis and Node.js is preferred.
Looking for Gayatri.
Data scientist.
Proficiency with Docker and Communication skills is plus.
"""

if "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")

doc = nlp(test_text)

print("\n Extracted Skills Per Sentence \n")

for i, sent in enumerate(doc.sents, start=1):
    sent_str = sent.text.strip()
    if not sent_str:
        continue
    sent_doc = nlp(sent_str)
    skills = [ent.text for ent in sent_doc.ents if ent.label_ == "SKILL"]
    print(f"Sentence {i}: {sent_str}")
    print("Skills found:", skills)
    
