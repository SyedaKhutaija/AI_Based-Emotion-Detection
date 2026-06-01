import pandas as pd
import random

# Define lists of employee feedback or tasks comments with their emotions
emotions_data = {
    'happy': [
        "I feel great today!", "The project was a big success.", "I love working with this team.",
        "Everything is going perfectly.", "I'm so excited about the new project.",
        "My manager praised my work.", "I had a very productive meeting today.",
        "The workspace environment is so positive.", "Successful launch today, feeling proud!",
        "Got a promotion today, so happy!", "Team collaboration is excellent.",
        "I'm really enjoying my career growth here.", "Feeling inspired by the leadership team.",
        "Our work culture is amazing.", "I completed my marathon project successfully.",
    ],
    'sad': [
        "I feel so down today.", "The client rejected the proposal.", "I'm feeling very lonely at work.",
        "Nothing seems to be working out.", "I'm really disappointed with my results.",
        "I'm feeling very low and unmotivated.", "It's been a tough week.", "I missed my deadline again.",
        "I feel ignored by my colleagues.", "My hard work wasn't recognized.",
        "Everything feels so dull and heavy.", "I'm struggling with personal issues.",
        "Not feeling like myself today.", "I feel overwhelmed with sadness.",
    ],
    'stressed': [
        "I have way too much work to do.", "The deadline is too tight.", "I'm feeling so burnt out.",
        "The pressure is becoming unbearable.", "I can't handle any more tasks right now.",
        "I'm constantly worried about meeting targets.", "This atmosphere is very tense.",
        "I haven't slept well because of work stress.", "The workload is killing me.",
        "Too many meetings and no time to focus.", "I feel completely exhausted.",
        "The expectations are way too high.", "I don't have enough time for everything.",
    ],
    'neutral': [
        "The work is okay.", "I completed the routine tasks.", "Met the team for a status update.",
        "The meeting was fine.", "Nothing unusual happened today.", "Went through the emails as usual.",
        "The presentation was average.", "It's just another normal workday.",
        "Finished the weekly reports.", "Waiting for the results of the survey.",
        "Standard procedure followed throughout the day.", "Attended the training session.",
        "I'm at my desk working as usual.", "The project is on track but moving slowly.",
    ],
    'anger': [
        "This is so frustrating!", "I can't believe they changed the requirements again.",
        "The team is not coordinating well at all.", "I'm very angry about the decision.",
        "Everything is going wrong, this is unacceptable.", "Why are we even doing this?",
        "Management has no idea what they are doing.", "I'm fed up with this toxic environment.",
        "Stop giving me useless and repetitive work!", "The miscommunication is driving me crazy.",
    ]
}

data_list = []
# Create a larger dataset by randomly combining or repeating (not ideal but works for academic start)
# For better quality, let's just make it enough for a small TF-IDF model.
# Aim for 200-300 rows for a basic demonstration.
for i in range(200):
    emotion = random.choice(list(emotions_data.keys()))
    text = random.choice(emotions_data[emotion])
    # Add some slight variation or just append
    data_list.append({'text': text, 'emotion': emotion})

df = pd.DataFrame(data_list)
df.to_csv('c:/Employee_detection/dataset/employee_emotions.csv', index=False)
print("Dataset created successfully at c:/Employee_detection/dataset/employee_emotions.csv")
