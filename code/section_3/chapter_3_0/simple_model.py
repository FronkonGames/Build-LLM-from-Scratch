from collections import Counter
import random

def build_simple_model(text: str) -> dict[str, Counter]:
    """
    Build a simple bigram model.
    For each word, track what words follow it.
    """
    words = text.lower().split()
    model = {}
    
    for i in range(len(words) - 1):
        current = words[i]
        next_word = words[i + 1]
        
        if current not in model:
            model[current] = Counter()
        model[current][next_word] += 1
    
    return model

def predict_next(model: dict, current_word: str) -> str:
    """Predict the most likely next word."""
    current_word = current_word.lower()
    
    if current_word not in model:
        return "[unknown]"
    
    # Get the most common next word
    return model[current_word].most_common(1)[0][0]

def generate_text(model: dict, start_word: str, length: int = 10) -> str:
    """Generate text by repeatedly predicting the next word."""
    words = [start_word.lower()]
    current = start_word.lower()
    
    for _ in range(length - 1):
        if current not in model:
            break
        # Sample from the distribution (weighted by frequency)
        choices = list(model[current].elements())
        current = random.choice(choices)
        words.append(current)
    
    return " ".join(words)


# Let's try it!
training_text = """
The hero draws his sword and faces the dragon.
The dragon breathes fire at the hero.
The hero dodges and strikes the dragon.
The dragon falls and the hero wins.
The hero returns to the castle with treasure.
"""

# Build the model
model = build_simple_model(training_text)

# See what the model learned
print("What follows 'the'?")
print(model.get("the", {}))

print("\nWhat follows 'hero'?")
print(model.get("hero", {}))

print("\nGenerated text starting with 'the':")
for i in range(3):
    print(f"  {i+1}. {generate_text(model, 'the', 8)}")
