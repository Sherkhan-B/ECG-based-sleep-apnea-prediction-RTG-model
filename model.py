import torch
import torch.nn as nn
import numpy as np

class DecisionTransformer(nn.Module):
    def __init__(self, state_dim, action_dim=2, hidden_dim=128, max_ep_len=5000, n_layers=3, n_heads=4):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.max_ep_len = max_ep_len
        
        # Project raw dimensions to uniform embedding size 'hidden_dim'
        self.embed_timestep = nn.Embedding(max_ep_len, hidden_dim)
        self.embed_return = nn.Linear(1, hidden_dim)
        self.embed_state = nn.Linear(state_dim, hidden_dim)
        self.embed_action = nn.Embedding(action_dim, hidden_dim)
        
        # Embedding Normalization and Regularization
        self.embed_ln = nn.LayerNorm(hidden_dim)
        self.embed_dropout = nn.Dropout(0.1)
        
        # Native PyTorch Transformer Encoder configured for Causal Masking
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=n_heads, 
            dim_feedforward=hidden_dim * 4, 
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-Layer Normalization 
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Predictor Head
        self.predict_action = nn.Linear(hidden_dim, action_dim)

        self._cached_mask_size = 0
        self.register_buffer("_causal_mask", torch.empty(0), persistent=False)

    def _ensure_mask_size(self, sz, device):
        # Generates an upper-triangular matrix of -inf to prevent looking ahead
        if sz > self._cached_mask_size:
            mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
            mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
            self._causal_mask = mask
            self._cached_mask_size = sz
        return self._causal_mask[:sz, :sz]

    def forward(self, states, actions, returns_to_go, timesteps):
        batch_size, seq_len = states.shape[:2]   # 3-D (feature states) or 4-D (Tier-1 FM chunk states)
        device = states.device

        if timesteps.max().item() >= self.max_ep_len:
            raise ValueError(
                f"timestep value {timesteps.max().item()} exceeds max_ep_len={self.max_ep_len}; "
                "increase max_ep_len when constructing the model."
            )
        
        # Project each raw stream into hidden_dim vectors
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        returns_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)
        
        # Add temporal positioning
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings
        
        # Interleave sequences -> [R, S, A, R, S, A...]
        stacked_inputs = torch.stack(
            (returns_embeddings, state_embeddings, action_embeddings), dim=2
        ).reshape(batch_size, 3 * seq_len, self.hidden_dim)
        
        # Apply Embedding Normalization and Dropout
        stacked_inputs = self.embed_ln(stacked_inputs)
        stacked_inputs = self.embed_dropout(stacked_inputs)
        
        # Apply causal mask and process
        causal_mask = self._ensure_mask_size(3 * seq_len, device)
        transformer_outputs = self.transformer(stacked_inputs, mask=causal_mask)
        
        # Extract state features (located at index 1 of every triplet)
        triplet_outputs = transformer_outputs.reshape(batch_size, seq_len, 3, self.hidden_dim)
        state_features = triplet_outputs[:, :, 1, :]
        
        # Predict actions from state representations
        action_logits = self.predict_action(state_features)
        
        return action_logits

if __name__ == "__main__":
    print("Testing Decision Transformer Forward Pass...")
    
    # Create dummy data matching our DataLoader shapes
    batch_size = 32
    seq_len = 20
    state_dim = np.load('data/processed_train_dataset.npz')['states'].shape[1]
    
    dummy_states = torch.randn(batch_size, seq_len, state_dim)
    dummy_actions = torch.randint(0, 2, (batch_size, seq_len))
    dummy_rtgs = torch.randn(batch_size, seq_len, 1)
    dummy_timesteps = torch.randint(0, 100, (batch_size, seq_len))
    
    # Initialize model
    model = DecisionTransformer(state_dim=state_dim)
    
    # Pass dummy data through the model
    logits = model(dummy_states, dummy_actions, dummy_rtgs, dummy_timesteps)
    
    print("\n--- Forward Pass Successful ---")
    print(f"Output Logits Shape: {logits.shape}") 
    print("Expected Shape:      torch.Size([32, 20, 2])")