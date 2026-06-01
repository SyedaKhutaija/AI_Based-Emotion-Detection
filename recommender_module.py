def get_go_recommendation(emotion):
    """
    Given an emotion from GoEmotions (27 classes), recommend suitable activities.
    Classes like: admiration, amusement, anger, annoyance, approval, caring, 
    confusion, curiosity, desire, disappointment, disapproval, disgust, 
    embarrassment, excitement, fear, gratitude, grief, joy, love, 
    nervousness, optimism, pride, realization, relief, remorse, 
    sadness, surprise, neutral.
    """
    emotion = emotion.lower()
    
    # 1. Positive/High Energy Emotions
    if emotion in ['admiration', 'amusement', 'approval', 'caring', 'desire', 'excitement', 'gratitude', 'joy', 'love', 'optimism', 'pride', 'relief', 'happy', 'excited']:
        return {
            'emotion_category': 'Positive & Energetic',
            'task_type': 'High Impact & Creative Tasks',
            'suggestions': [
                "Ideate for new projects or feature enhancements.",
                "Conduct leadership or mentoring sessions.",
                "Focus on complex problem solving or core architecture design.",
                "Share your positive feedback with the team.",
                "Explore innovative ideas for long-term growth."
            ],
            'reason': "Your high energy and positive mindset are ideal for high-impact or innovative tasks."
        }
    
    # 2. Neutral or Balanced Emotions
    elif emotion in ['neutral', 'realization', 'relief', 'curiosity', 'surprise', 'calm']:
        return {
            'emotion_category': 'Balanced & Focused',
            'task_type': 'Operational or Analytical Tasks',
            'suggestions': [
                "Update documentation or project trackers.",
                "Conduct systematic code reviews or testing.",
                "Analyze existing data trends and reports.",
                "Review the ongoing sprint tickets and milestones.",
                "Focus on steady professional development."
            ],
            'reason': "Ideal for maintaining momentum and finishing regular workflows."
        }
    
    # 3. Negative, High Stress, or Reflexive Emotions
    elif emotion in ['anger', 'annoyance', 'confusion', 'disappointment', 'disapproval', 'disgust', 'embarrassment', 'fear', 'grief', 'nervousness', 'remorse', 'sadness', 'sad', 'disappointed']:
        return {
            'emotion_category': 'Low Energy or Stressful',
            'task_type': 'Reflective or Simple Tasks',
            'suggestions': [
                "Fix minor UI/UX bugs or low-priority issues.",
                "Clear your digital workspace and organize trackers.",
                "Reach out for feedback or casual team interaction.",
                "Perform light reading or research in your domain.",
                "Take a short break to recharge and manage stress."
            ],
            'reason': "Focusing on manageable tasks helps to ease pressure and regain focus."
        }
    
    else:
        # Default or fallback
        return {
            'emotion_category': 'General State',
            'task_type': 'Main Task Focus',
            'suggestions': ["Focus on your main priority for the day.", "Review your current to-do list."],
            'reason': "Select a task that matches your current comfort and energy levels."
        }

if __name__ == "__main__":
    print(get_go_recommendation('joy'))
    print(get_go_recommendation('sadness'))
