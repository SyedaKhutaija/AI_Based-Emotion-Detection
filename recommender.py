def get_task_recommendation(emotion_input):
    """
    Suggest activities based on detected emotion.
    Emotion can come from either text (happy, sad, etc) or image (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral).
    """
    emotion = emotion_input.lower()
    
    # Emotion Mapping and Recommendations
    # Positive: Happy, Surprise, Joy, Creative
    # Neutral: Calm, Neutral, Focus
    # Negative/Stressed: Angry, Sad, Fear, Disgust, Stressed
    
    if emotion in ['happy', 'joy', 'surprise', 'love', 'excited']:
        return {
            'emotion_category': 'Positive/Energetic',
            'task_type': 'High Impact & Creative Tasks',
            'suggestions': [
                'Facilitate a team brainstorming session.',
                'Work on complex logic or performance optimization.',
                'Present your ideas to the core stakeholders.',
                'Start a new R&D prototype.',
                'Share your positive energy via mentoring sessions.'
            ],
            'reason': 'Your high energy and positive state are ideal for innovation and collaboration.'
        }
    elif emotion in ['neutral', 'calm', 'focus', 'stable']:
        return {
            'emotion_category': 'Steady/Balanced',
            'task_type': 'Operational & Core Work',
            'suggestions': [
                'Update project documentation and reports.',
                'Review and resolve mid-priority tickets.',
                'Conduct systematic code reviews.',
                'Refine existings features based on feedback.',
                'Plan the next sprint or weekly milestones.'
            ],
            'reason': 'A calm, neutral state is perfect for consistent performance and detail-oriented work.'
        }
    elif emotion in ['sad', 'disappointed', 'lonely', 'bored']:
        return {
            'emotion_category': 'Low Energy/Needs Support',
            'task_type': 'Reflective & Supportive Tasks',
            'suggestions': [
                'Fix minor UI/UX bugs or low-priority issues.',
                'Engage in light research or reading related to your field.',
                'Organize your digital workspace.',
                'Reach out to a peer for a casual chat or feedback.',
                'Take a short break to recharge.'
            ],
            'reason': 'Building back momentum with manageable tasks can help improve your mood.'
        }
    elif emotion in ['angry', 'frustrated', 'fear', 'disgust', 'stressed']:
        return {
            'emotion_category': 'High Stress/Alert',
            'task_type': 'Relaxation & Simple Tasks',
            'suggestions': [
                'Focus on individual, non-collaborative documentation.',
                'Clear your email inbox or organize project trackers.',
                'Perform a quick walkthrough of already completed work.',
                'Go for a short walk or practice mindfulness.',
                'Seek support from a mentor or supervisor if needed.'
            ],
            'reason': 'Reducing cognitive load helps manage stress levels and regain emotional balance.'
        }
    else:
        # Default or fallback
        return {
            'emotion_category': 'General',
            'task_type': 'Self-Select Tasks',
            'suggestions': ['Focus on your main priority for the day.', 'Review your current to-do list.'],
            'reason': 'Choose a task that matches your current comfort and energy level.'
        }

if __name__ == "__main__":
    print(get_task_recommendation('Angry'))
    print(get_task_recommendation('Happy'))
