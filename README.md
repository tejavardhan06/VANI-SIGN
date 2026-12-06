# Vani-Sign

A Windows app that turns camera signs into words and text or speech into sign videos.

The project focuses on daily communication and emergency situations. It has two main parts: recognizing signs from the camera and playing sign videos for typed or spoken sentences.

## Run the app

Double-click **Vani-Sign.cmd**.

The app needs Python 3.12 and the packages in `requirements.txt`. Run `setup.ps1` to install them. Sentence rewriting also needs Ollama with **qwen2.5:3b** installed and running.

For a new setup, open PowerShell in the project folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```
5
After installing Ollama, download the sentence model once:

```powershell
ollama pull qwen2.5:3b
```

The app uses saved videos and the local model after setup. The camera opens automatically when the app starts.

## What it does

- **Camera to words:** Recognizes Accident, Call, Doctor, Help and Pain using the trained RNN.
- **Text to signs:** Plays saved sign videos for the words in your sentence.
- **Speech to signs:** Converts microphone speech to text, then plays the sign videos.
- **Sentence rewriting:** Uses Qwen2.5 to try different wording when sign videos are missing. It waits up to **10 seconds**. If no suitable rewrite is ready, it marks missing words and continues with partial playback.

Lower your hands briefly between signs, or press **Next sign / retry recognition**. For a phone camera, start OBS Virtual Camera and select its camera number in **Camera & preferences**.

## How to use it

### Recognize a sign

1. Keep your hands visible in the camera.
2. Perform one of the five supported signs for about 2-3 seconds.
3. Read the detected word at the top. **Current recognition** shows whether the app is gathering frames, checking a sign or uncertain.
4. Lower your hands before the next sign. Use **Clear transcript** to clear the recorded words.

### Play signs from text or speech

Type a sentence and press **Play sentence**, or press **Speak** and say the sentence. The app highlights the current word while its video plays. Use **Stop** to cancel and **Browse signs** to see which words have videos.

For example, if some words in "I need some water" are missing, the NLP model may produce "water please" using available videos. The result depends on the available words and the model's meaning check. The generated sentence is shown in the window.

Common grammar words such as articles and present-tense "is/am/are" are removed during sentence preparation. Important unknown words are kept visible. If rewriting fails, partial playback is clearly labeled because it may not convey the full message.

### Change settings

Open **Camera & preferences** to select the camera, choose Fast or Full precision tracking, change video speed, or turn animations on or off. For speech, select en-US or en-GB and use the Windows default microphone. Press **Check sentence AI** to check the local language model.

## How the project works

**Camera:** OpenCV reads the camera frames. MediaPipe finds hand points. These points are converted into numbers, and the RNN uses their movement over time to predict a sign.

**Text and speech:** Windows speech recognition supplies text from the microphone. The app prepares the sentence and looks for matching videos. If important words are missing, Qwen2.5 tries a new sentence using available signs. The app checks the result before starting playback.

The RNN handles visual sign recognition. Qwen2.5 handles sentence rewriting. They are separate models with different jobs.

## Project files

| File or folder | Purpose |
|---|---|
| `Vani-Sign.cmd`, `start.ps1` | Start the app |
| `desktop.py` | Window, camera, microphone and video player |
| `sign_language.py` | Prepare sentence words and find matching videos |
| `sentence_nlp.py` | Rewrite sentences using the local Qwen2.5 model |
| `live_translation.py` | Collect camera frames and confirm detected words |
| `hospital_model.py` | Turn hand points into numbers for the RNN |
| `recurrent_model.py` | Load the RNN and recognize the five signs |
| `models/rnn/model.npz` | Saved RNN model |
| `data/sign_videos/` | Sign videos and their source records |
| `data/*.zip` | Original training dataset archive |
| `requirements.txt`, `setup.ps1` | Required packages and setup |
| `.venv/`, `.runtime/` | Python packages and window libraries needed by the app |

## Models and limits

- **Sign recognition:** A vanilla RNN with 48 hidden units, trained for five signs.
- **Sentence rewriting:** The pretrained Qwen2.5-3B language model, run locally through Ollama.
- More playback videos do not add new camera-recognition classes.
- Sentence rewriting can make mistakes. Word-video playback does not produce complete ISL grammar or facial expressions.

## Common problems

| Problem | What to try |
|---|---|
| Camera does not open | Close other camera apps, check Windows permissions and select the correct camera number |
| Recognition seems stuck | Lower both hands briefly or press **Next sign / retry recognition** |
| Sentence AI is unavailable | Start Ollama, check that `qwen2.5:3b` is installed and press **Check sentence AI** |
| A word has no video | Check **Browse signs**; the app will try rewriting or continue with clearly marked partial playback |

Sources: [Sign videos](https://huggingface.co/datasets/silentone0725/Indian_Sign_Language_Data.gov_Rencoded) and [original training dataset](https://data.mendeley.com/datasets/2vfdm42337/1).
