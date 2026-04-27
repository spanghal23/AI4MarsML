import torch
from tqdm import tqdm

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))
from src.scripts.additional import Encoder as E


def train(epochs, dataloader, optimizer=None, numLayers=9, mom=0.9995, device=None, lr=1e-4):
    """
    Function used to train the dino encoder using the Student-Teacher method, for a specified number of epochs.
    
    Args:
        epochs: (int) number of epochs to train for
        dataloader: (iterable) Provides multiple global and local crops to be used by the student and teacher during training
        optimizer: (optim.Optimizer | None) Optional optimizer. If None, uses AdamW on trainable parameters.
        numLayers: (int) Number of layers to freeze. All layers afterward will get retrained
        mom= (float) Momentum coefficient for teacher updates.
        lr: (float) Learning rate used when optimizer is not provided.
    Returns:
        tuple[nn.Module, list[float]]: trained encoder and average loss per epoch

    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    #Initialize the Encoder class
    encoder = E.Encoder().to(device)

    #Freeze the weights of the student and teacher
    encoder.freezeWts(numLayers)

    if optimizer is None:
        trainable_params = [param for param in encoder.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    epoch_losses = []

    #Train based on the number of epoch
    for epoch in range(epochs):
        print('Epoch %d' % (epoch+1))
        print('\nTraining...')
        running_loss = 0.0
        num_steps = 0
        
        for batch in tqdm(dataloader):
            global_crops = [crop.to(device) for crop in batch["global_crops"]]
            local_crops = [crop.to(device) for crop in batch["local_crops"]]

            # Teacher sees only global crops.
            with torch.no_grad():
                teacher_views = [encoder.forward(crop, use_teacher=True) for crop in global_crops]

            # Student sees both global and local crops.
            student_views = [encoder.forward(crop, use_teacher=False) for crop in (global_crops + local_crops)]
            teacher_target = torch.stack(teacher_views, dim=0).mean(dim=0)

            # Average distillation loss across student views.
            losses = [encoder.loss(student_view, teacher_target) for student_view in student_views]
            epoch_loss = torch.stack(losses).mean()

            #Back propagation
            optimizer.zero_grad()
            epoch_loss.backward()
            optimizer.step()

            #Update the teacher
            encoder.updateTeacher(mom)

            running_loss += epoch_loss.item()
            num_steps += 1

        avg_loss = running_loss / max(num_steps, 1)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch + 1} loss: {avg_loss:.6f}")

    return encoder, epoch_losses

