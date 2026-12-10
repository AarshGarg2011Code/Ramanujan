"""
Language Model Training with PyTorch
A complete single-file implementation of a character-level language model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
import os

# ==================== CONFIGURATION ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EMBEDDING_DIM = 64  # Reduced
HIDDEN_DIM = 128    # Reduced
NUM_LAYERS = 1      # Reduced
VOCAB_SIZE = 256
BATCH_SIZE = 64     # Increased for faster processing
LEARNING_RATE = 0.001
EPOCHS = 3          # Reduced for testing
SEQUENCE_LENGTH = 50  # Reduced
DROPOUT = 0.2       # Reduced

print(f"Using device: {DEVICE}")

# ==================== DATASET ====================
class TextDataset(Dataset):
    """Character-level text dataset"""
    
    def __init__(self, text, seq_length=100):
        self.text = text
        self.seq_length = seq_length
        self.vocab_size = len(set(text))
        
    def __len__(self):
        return len(self.text) - self.seq_length
    
    def __getitem__(self, idx):
        # Input: sequence of characters
        input_seq = self.text[idx:idx + self.seq_length]
        # Target: next character
        target = self.text[idx + self.seq_length]
        
        # Convert to tensor
        input_tensor = torch.tensor([ord(c) % VOCAB_SIZE for c in input_seq], dtype=torch.long)
        target_tensor = torch.tensor(ord(target) % VOCAB_SIZE, dtype=torch.long)
        
        return input_tensor, target_tensor

# ==================== MODEL ====================
class LanguageModel(nn.Module):
    """LSTM-based Language Model"""
    
    def __init__(self, vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM, 
                 hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super(LanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.embedding(x)
        x = self.dropout(x)
        lstm_out, (hidden, cell) = self.lstm(x)
        # Use last hidden state
        x = self.fc(lstm_out[:, -1, :])
        return x

# ==================== TRAINING FUNCTION ====================
def train_model(model, train_loader, val_loader, epochs, learning_rate):
    """Train the language model"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=3)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            if (batch_idx + 1) % max(1, len(train_loader) // 5) == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {loss.item():.4f}")
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}\n")
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model.pt')
            print("✓ Best model saved!")
    
    # Load best model
    model.load_state_dict(torch.load('best_model.pt'))
    return model

# ==================== TEXT GENERATION ====================
def generate_text(model, prompt, length=200, temperature=1.0):
    """Generate text using the trained model"""
    
    model.eval()
    text = prompt
    
    with torch.no_grad():
        for _ in range(length):
            # Get last sequence_length characters
            input_text = text[-SEQUENCE_LENGTH:]
            input_tensor = torch.tensor([ord(c) % VOCAB_SIZE for c in input_text], 
                                       dtype=torch.long).unsqueeze(0).to(DEVICE)
            
            # Generate prediction
            output = model(input_tensor)
            
            # Apply temperature
            output = output / temperature
            probs = torch.softmax(output, dim=-1)
            next_char_idx = torch.multinomial(probs[0], 1).item()
            next_char = chr(next_char_idx)
            
            text += next_char
            
            # Stop at period or newline for natural conversation breaks
            if next_char in '.!?\n':
                break
    
    return text

# ==================== CONVERSATION INTERFACE ====================
def chat_with_model(model, max_response_length=80, temperature=0.8):
    """Interactive conversation loop with the trained model"""
    
    print("\n" + "="*60)
    print("Welcome to IronGPT - Conversational AI")
    print("="*60)
    print("Type your message and press Enter. Type 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nGoodbye!")
            break
        
        if not user_input:
            print("Please enter a message.\n")
            continue
        
        # Generate response
        response = generate_text(model, user_input, length=max_response_length, temperature=temperature)
        
        # Clean up response (remove the original input)
        if response.startswith(user_input):
            response = response[len(user_input):].strip()
        
        print(f"IronGPT: {response}\n")

# ==================== MAIN ====================
if __name__ == "__main__":
    print("=" * 60)
    print("Language Model Training with PyTorch")
    print("=" * 60)
    
    # Load or create training data - Conversational dataset
    sample_text = """
    User: Hello! How are you?
    AI: I'm doing well, thank you for asking! How can I help you today?
    User: What can you do?
    AI: I can help answer questions, have conversations, and provide information on various topics.
    User: Tell me about artificial intelligence.
    AI: Artificial intelligence is the simulation of human intelligence by computers. It includes machine learning, deep learning, and natural language processing.
    User: That sounds interesting!
    AI: Yes, AI is transforming many industries and making a big impact on our world.
    User: Can you help me learn programming?
    AI: Absolutely! I can help you learn programming concepts, explain code, and guide you through projects.
    User: What's the best programming language to learn?
    AI: That depends on your goals. Python is great for beginners, JavaScript for web development, and C++ for performance-critical applications.
    User: I want to build a chatbot.
    AI: Great choice! You can start with Python and libraries like PyTorch or TensorFlow to build a chatbot.
    User: How long does it take to learn?
    AI: It varies, but with consistent practice, you can build basic applications in a few months.
    User: What's the first step?
    AI: Start by learning Python basics, then move to data structures, and finally explore machine learning libraries.
    User: Thanks for your help!
    AI: You're welcome! Feel free to ask if you have more questions. Good luck with your learning!
    User: I appreciate your assistance.
    AI: Happy to help! Remember, persistence and practice are key to success in programming.
    User: What's your favorite topic?
    AI: I enjoy discussing technology, science, and learning. But my favorite is helping people achieve their goals.
    User: Do you have any advice?
    AI: Stay curious, keep learning, and don't be afraid to make mistakes. They're valuable learning opportunities.
    User: That's wise advice.
    AI: I hope it helps you on your journey. Technology and learning are constantly evolving.
    """ * 10  # Repeat to make it larger for better training
    
    print(f"Dataset size: {len(sample_text)} characters")
    print(f"Unique characters: {len(set(sample_text))}")
    
    # Create dataset and dataloaders
    dataset = TextDataset(sample_text, seq_length=SEQUENCE_LENGTH)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")
    
    # Initialize model
    model = LanguageModel(vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM,
                         hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, 
                         dropout=DROPOUT).to(DEVICE)
    
    print(f"\nModel Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(model)
    
    # Train model
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60 + "\n")
    
    model = train_model(model, train_loader, val_loader, EPOCHS, LEARNING_RATE)
    
    # Show some example responses
    print("\n" + "="*60)
    print("Sample AI Responses")
    print("="*60 + "\n")
    
    sample_prompts = [
        "Hello",
        "What can you",
        "Tell me about"
    ]
    
    for prompt in sample_prompts:
        generated = generate_text(model, prompt, length=80, temperature=0.7)
        print(f"User: {prompt}")
        print(f"AI: {generated}\n")
    
    print("Training complete! Model saved as 'best_model.pt'")
    
    # Start interactive conversation
    chat_with_model(model, max_response_length=80, temperature=0.8)
