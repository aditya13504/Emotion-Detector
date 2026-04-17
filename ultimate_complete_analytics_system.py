"""
COMPLETE UNIFIED EMOTION SYSTEM - VERBOSE DETAILED OUTPUT VERSION
Real-Time Emotion Detection with DETAILED PRINTOUT of ALL 9 LAYERS

This version prints COMPLETE information from every layer in real-time.
Warning: Output will be extensive! Perfect for analysis and debugging.

All 9 Layers with FULL DETAILED OUTPUT:
1. VAD Dimensional Model - Complete VAD values and interpretations
2. Emotion Chronometry - Full temporal dynamics with timestamps
3. Cognitive Appraisal - All 5 appraisal dimensions detailed
4. Opponent Process - Complete opponent predictions and strength
5. Emotion Regulation - Detailed regulation decisions and effects
6. Cultural & Social - Full cultural analysis and suppression
7. Biopsychological - All hormones, body states, indices detailed
8. Memory & Mood - Complete mood tracking and memory analysis
9. EKF Uncertainty - Full uncertainty quantification and confidence

Author: Senior AI Engineer
Version: VERBOSE DETAILED - COMPLETE OUTPUT FROM ALL LAYERS
"""

import cv2, time, tensorflow as tf
import numpy as np
import pandas as pd
from ultralytics import YOLO
from deepface import DeepFace
from collections import Counter, defaultdict, deque
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# ===================== CONFIGURATION =====================
VAD_MAPPING = {
    'happy': {'valence': 0.980, 'arousal': 0.824, 'dominance': 0.794},
    'sad': {'valence': 0.225, 'arousal': 0.333, 'dominance': 0.149},
    'angry': {'valence': 0.167, 'arousal': 0.820, 'dominance': 0.700},
    'fear': {'valence': 0.179, 'arousal': 0.767, 'dominance': 0.149},
    'surprise': {'valence': 0.865, 'arousal': 0.900, 'dominance': 0.600},
    'disgust': {'valence': 0.192, 'arousal': 0.627, 'dominance': 0.517},
    'neutral': {'valence': 0.500, 'arousal': 0.500, 'dominance': 0.500}
}

BIOPSYCH_PROFILES = {
    'happy': {'dopamine': 0.85, 'serotonin': 0.80, 'cortisol': 0.20, 'heart_rate': 0.60, 'tension': 0.30},
    'sad': {'dopamine': 0.25, 'serotonin': 0.30, 'cortisol': 0.60, 'heart_rate': 0.45, 'tension': 0.70},
    'angry': {'dopamine': 0.70, 'serotonin': 0.30, 'cortisol': 0.85, 'heart_rate': 0.85, 'tension': 0.90},
    'fear': {'dopamine': 0.45, 'serotonin': 0.35, 'cortisol': 0.95, 'heart_rate': 0.90, 'tension': 0.85},
    'surprise': {'dopamine': 0.75, 'serotonin': 0.60, 'cortisol': 0.55, 'heart_rate': 0.75, 'tension': 0.60},
    'disgust': {'dopamine': 0.35, 'serotonin': 0.40, 'cortisol': 0.65, 'heart_rate': 0.50, 'tension': 0.65},
    'neutral': {'dopamine': 0.50, 'serotonin': 0.55, 'cortisol': 0.35, 'heart_rate': 0.50, 'tension': 0.40}
}

CULTURAL_DISPLAY_RULES = {
    'collectivistic_south_asian': {
        'happy': 0.9, 'sad': 0.4, 'angry': 0.3, 'fear': 0.4,
        'surprise': 0.8, 'disgust': 0.5, 'neutral': 1.0
    }
}

OPPONENT_EMOTIONS = {
    'happy': 'sad', 'sad': 'happy', 'angry': 'fear', 
    'fear': 'angry', 'surprise': 'neutral', 'disgust': 'neutral'
}

REGULATION_STRATEGIES = {
    'reappraisal': {'effectiveness': 0.90, 'effort': 0.60, 'name': 'Reappraisal (Cognitive Change)'},
    'suppression': {'effectiveness': 0.50, 'effort': 0.70, 'name': 'Suppression (Response Modulation)'},
    'acceptance': {'effectiveness': 0.75, 'effort': 0.30, 'name': 'Acceptance (Mindfulness)'}
}

CAPTURE_DURATION = 10
CONFIDENCE_THRESHOLD = 0.5
FRAME_SKIP = 1


# ===================== EXTENDED KALMAN FILTER =====================
class EmotionEKF:
    """Extended Kalman Filter with detailed tracking."""

    def __init__(self):
        self.state = np.array([0.5, 0.5, 0.5, 0.5])
        self.P = np.eye(4) * 0.5
        self.Q = np.eye(4) * 0.01
        self.R = np.eye(4) * 0.1
        self.F = np.diag([0.95, 0.95, 0.95, 0.90])
        self.H = np.eye(4)
        self.K = np.zeros((4, 4))
        self.innovation = np.zeros(4)
        self.total_uncertainty = 0.5
        self.aleatoric_uncertainty = 0.1
        self.epistemic_uncertainty = 0.0
        self.prediction_confidence = 0.67

    def predict(self):
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.state = np.clip(self.state, 0, 1)

    def update(self, measurement, confidence):
        R_adjusted = self.R * (1.0 / (confidence + 0.1))
        self.innovation = measurement - (self.H @ self.state)
        S = self.H @ self.P @ self.H.T + R_adjusted

        try:
            self.K = self.P @ self.H.T @ np.linalg.inv(S)
        except:
            self.K = self.P @ self.H.T @ np.linalg.pinv(S)

        self.state = self.state + self.K @ self.innovation
        self.P = (np.eye(4) - self.K @ self.H) @ self.P
        self.state = np.clip(self.state, 0, 1)

        self.total_uncertainty = np.trace(self.P)
        self.aleatoric_uncertainty = np.trace(R_adjusted) / 4.0
        self.epistemic_uncertainty = (1.0 - confidence) * 0.5
        self.prediction_confidence = 1.0 / (1.0 + self.total_uncertainty)

    def get_detailed_state(self):
        std = np.sqrt(np.diag(self.P))
        return {
            'state': self.state.copy(),
            'valence': self.state[0],
            'arousal': self.state[1],
            'dominance': self.state[2],
            'intensity': self.state[3],
            'covariance_matrix': self.P.copy(),
            'std_valence': std[0],
            'std_arousal': std[1],
            'std_dominance': std[2],
            'std_intensity': std[3],
            'kalman_gain': self.K.copy(),
            'innovation': self.innovation.copy(),
            'total_uncertainty': self.total_uncertainty,
            'aleatoric_uncertainty': self.aleatoric_uncertainty,
            'epistemic_uncertainty': self.epistemic_uncertainty,
            'prediction_confidence': self.prediction_confidence,
            'lower_95_valence': max(0, self.state[0] - 2*std[0]),
            'upper_95_valence': min(1, self.state[0] + 2*std[0]),
            'lower_95_arousal': max(0, self.state[1] - 2*std[1]),
            'upper_95_arousal': min(1, self.state[1] + 2*std[1])
        }


# ===================== VERBOSE EMOTION EVOLUTION ENGINE =====================
class VerboseEmotionEngine:
    """
    Emotion evolution engine with DETAILED VERBOSE OUTPUT.
    Prints complete information from all 9 layers.
    """

    def __init__(self, culture='collectivistic_south_asian'):
        self.ekf = EmotionEKF()
        self.baseline_mood = 0.50
        self.current_mood = 0.50
        self.emotional_inertia = 0.45
        self.emotional_memory = []
        self.cortisol = 0.35
        self.dopamine = 0.50
        self.serotonin = 0.55
        self.heart_rate = 0.50
        self.muscle_tension = 0.40
        self.stress_index = 0.40
        self.culture = culture
        self.display_rules = CULTURAL_DISPLAY_RULES[culture]
        self.regulation_active = False
        self.regulation_strategy = 'reappraisal'
        self.regulation_success_rate = 0.0
        self.opponent_strength = 0.0
        self.opponent_emotion = None
        self.time_in_emotion = 0.0
        self.appraisal_scores = {
            'novelty': 0.5, 'pleasantness': 0.5, 'goal_relevance': 0.5,
            'coping_potential': 0.5, 'norm_compatibility': 0.5
        }
        self.current_episode = None
        self.episode_start_time = 0
        self.peak_intensity = 0
        self.emotion_episodes = []
        self.evolution_log = []
        self.frame_count = 0

    def print_separator(self, title=""):
        print("\n" + "="*80)
        if title:
            print(f"  {title}")
            print("="*80)

    def print_layer_header(self, layer_num, layer_name):
        print(f"\n{'─'*80}")
        print(f"LAYER {layer_num}: {layer_name}")
        print(f"{'─'*80}")

    def run_verbose_evolution_loop(self, emotion, confidence, timestamp):
        """
        Complete evolution loop with DETAILED VERBOSE OUTPUT.
        Prints every detail from all 9 layers.
        """

        self.frame_count += 1

        self.print_separator(f"FRAME {self.frame_count} - EMOTION EVOLUTION LOOP")
        print(f"Timestamp: {timestamp:.2f}s")
        print(f"Raw Detection: {emotion.upper()} (Confidence: {confidence*100:.1f}%)")

        # ═════════════════════════════════════════════════════════════
        # LAYER 9: EXTENDED KALMAN FILTER (Uncertainty Tracking)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(9, "EXTENDED KALMAN FILTER (Uncertainty Tracking)")

        vad = VAD_MAPPING[emotion]
        measurement = np.array([vad['valence'], vad['arousal'], vad['dominance'], confidence])

        print(f"\nMeasurement Vector:")
        print(f"  • Valence: {measurement[0]:.3f}")
        print(f"  • Arousal: {measurement[1]:.3f}")
        print(f"  • Dominance: {measurement[2]:.3f}")
        print(f"  • Intensity: {measurement[3]:.3f}")

        print(f"\nEKF Prediction Step:")
        self.ekf.predict()
        print(f"  • Predicted State: [{self.ekf.state[0]:.3f}, {self.ekf.state[1]:.3f}, {self.ekf.state[2]:.3f}, {self.ekf.state[3]:.3f}]")

        print(f"\nEKF Update Step:")
        self.ekf.update(measurement, confidence)
        ekf_state = self.ekf.get_detailed_state()

        print(f"  • Updated State: [{ekf_state['valence']:.3f}, {ekf_state['arousal']:.3f}, {ekf_state['dominance']:.3f}, {ekf_state['intensity']:.3f}]")
        print(f"  • Innovation (Prediction Error): {np.linalg.norm(ekf_state['innovation']):.3f}")
        print(f"  • Total Uncertainty: {ekf_state['total_uncertainty']:.3f}")
        print(f"  • Aleatoric Uncertainty (Data): {ekf_state['aleatoric_uncertainty']:.3f}")
        print(f"  • Epistemic Uncertainty (Model): {ekf_state['epistemic_uncertainty']:.3f}")
        print(f"  • Prediction Confidence: {ekf_state['prediction_confidence']:.2f}")
        print(f"\n  Standard Deviations (1-sigma):")
        print(f"    - Valence: ±{ekf_state['std_valence']:.3f}")
        print(f"    - Arousal: ±{ekf_state['std_arousal']:.3f}")
        print(f"\n  95% Confidence Intervals:")
        print(f"    - Valence: [{ekf_state['lower_95_valence']:.3f}, {ekf_state['upper_95_valence']:.3f}]")
        print(f"    - Arousal: [{ekf_state['lower_95_arousal']:.3f}, {ekf_state['upper_95_arousal']:.3f}]")

        # ═════════════════════════════════════════════════════════════
        # LAYER 1: VAD DIMENSIONAL MODEL (Emotion Representation)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(1, "VAD DIMENSIONAL MODEL (Emotion Representation)")

        valence = ekf_state['valence']
        arousal = ekf_state['arousal']
        dominance = ekf_state['dominance']

        print(f"\nEKF-Smoothed VAD Values:")
        print(f"  • VALENCE (Pleasure): {valence:.3f}")
        print(f"    → Interpretation: {'Very Negative' if valence < 0.2 else 'Negative' if valence < 0.4 else 'Neutral' if valence < 0.6 else 'Positive' if valence < 0.8 else 'Very Positive'}")
        print(f"  • AROUSAL (Activation): {arousal:.3f}")
        print(f"    → Interpretation: {'Very Calm' if arousal < 0.2 else 'Calm' if arousal < 0.4 else 'Moderate' if arousal < 0.6 else 'Aroused' if arousal < 0.8 else 'Very Aroused'}")
        print(f"  • DOMINANCE (Control): {dominance:.3f}")
        print(f"    → Interpretation: {'Submissive' if dominance < 0.3 else 'Moderate Control' if dominance < 0.7 else 'Dominant'}")

        print(f"\nEmotion Classification:")
        print(f"  • Primary Emotion: {emotion.upper()}")
        print(f"  • Intensity: {ekf_state['intensity']:.2f}")

        # ═════════════════════════════════════════════════════════════
        # LAYER 3: COGNITIVE APPRAISAL THEORY (Why This Emotion?)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(3, "COGNITIVE APPRAISAL THEORY (Why This Emotion?)")

        self.appraisal_scores['novelty'] = arousal
        self.appraisal_scores['pleasantness'] = valence
        self.appraisal_scores['goal_relevance'] = ekf_state['intensity']
        self.appraisal_scores['coping_potential'] = dominance
        self.appraisal_scores['norm_compatibility'] = 0.7 if valence > 0.5 else 0.4

        print(f"\nAppraisal Dimensions (Scherer's CPM Model):")
        print(f"  1. NOVELTY (Is it new/unexpected?):")
        print(f"     → Score: {self.appraisal_scores['novelty']:.2f}")
        print(f"     → {'High novelty' if self.appraisal_scores['novelty'] > 0.7 else 'Moderate novelty' if self.appraisal_scores['novelty'] > 0.4 else 'Low novelty'}")

        print(f"  2. PLEASANTNESS (Is it pleasant?):")
        print(f"     → Score: {self.appraisal_scores['pleasantness']:.2f}")
        print(f"     → {'Pleasant event' if self.appraisal_scores['pleasantness'] > 0.6 else 'Unpleasant event' if self.appraisal_scores['pleasantness'] < 0.4 else 'Neutral event'}")

        print(f"  3. GOAL RELEVANCE (Does it matter to my goals?):")
        print(f"     → Score: {self.appraisal_scores['goal_relevance']:.2f}")
        print(f"     → {'Highly relevant' if self.appraisal_scores['goal_relevance'] > 0.7 else 'Moderately relevant' if self.appraisal_scores['goal_relevance'] > 0.4 else 'Not relevant'}")

        print(f"  4. COPING POTENTIAL (Can I handle this?):")
        print(f"     → Score: {self.appraisal_scores['coping_potential']:.2f}")
        print(f"     → {'Can cope well' if self.appraisal_scores['coping_potential'] > 0.6 else 'Limited coping' if self.appraisal_scores['coping_potential'] < 0.4 else 'Moderate coping'}")

        print(f"  5. NORM COMPATIBILITY (Does it fit social norms?):")
        print(f"     → Score: {self.appraisal_scores['norm_compatibility']:.2f}")
        print(f"     → {'Socially appropriate' if self.appraisal_scores['norm_compatibility'] > 0.6 else 'Socially questionable'}")

        appraisal_intensity = np.mean(list(self.appraisal_scores.values()))
        print(f"\nOverall Appraisal Intensity: {appraisal_intensity:.2f}")

        # ═════════════════════════════════════════════════════════════
        # LAYER 7: BIOPSYCHOLOGICAL INPUTS (Body-Brain Connection)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(7, "BIOPSYCHOLOGICAL INPUTS (Body-Brain Connection)")

        bio = BIOPSYCH_PROFILES[emotion]
        change_rate = (1.0 - self.emotional_inertia) * 0.3

        print(f"\nHormone System (Neuroendocrine):")
        old_cortisol = self.cortisol
        self.cortisol = self.cortisol * (1 - change_rate) + bio['cortisol'] * change_rate
        print(f"  • CORTISOL (Stress Hormone):")
        print(f"    → Current: {self.cortisol:.3f} (was {old_cortisol:.3f})")
        print(f"    → Target: {bio['cortisol']:.3f}")
        print(f"    → Change: {'+' if self.cortisol > old_cortisol else ''}{(self.cortisol - old_cortisol):.3f}")

        old_dopamine = self.dopamine
        self.dopamine = self.dopamine * (1 - change_rate) + bio['dopamine'] * change_rate
        print(f"  • DOPAMINE (Reward & Motivation):")
        print(f"    → Current: {self.dopamine:.3f} (was {old_dopamine:.3f})")
        print(f"    → Target: {bio['dopamine']:.3f}")

        old_serotonin = self.serotonin
        self.serotonin = self.serotonin * (1 - change_rate) + bio['serotonin'] * change_rate
        print(f"  • SEROTONIN (Mood Regulation):")
        print(f"    → Current: {self.serotonin:.3f} (was {old_serotonin:.3f})")
        print(f"    → Target: {bio['serotonin']:.3f}")

        print(f"\nBody State (Physiological Response):")
        self.heart_rate = self.heart_rate * 0.7 + bio['heart_rate'] * 0.3
        print(f"  • Heart Rate: {self.heart_rate:.2f}")
        print(f"    → {'Very elevated (racing)' if self.heart_rate > 0.8 else 'Elevated' if self.heart_rate > 0.6 else 'Normal' if self.heart_rate > 0.4 else 'Low (calm)'}")

        self.muscle_tension = self.muscle_tension * 0.7 + bio['tension'] * 0.3
        print(f"  • Muscle Tension: {self.muscle_tension:.2f}")
        print(f"    → {'Very tense (ready for action)' if self.muscle_tension > 0.8 else 'Tense' if self.muscle_tension > 0.6 else 'Moderate' if self.muscle_tension > 0.4 else 'Relaxed'}")

        self.stress_index = (self.cortisol * 0.5 + arousal * 0.3 + (1 - self.serotonin) * 0.2)
        print(f"\nComposite Indices:")
        print(f"  • STRESS INDEX: {self.stress_index:.2f}")
        print(f"    → Formula: Cortisol×0.5 + Arousal×0.3 + (1-Serotonin)×0.2")
        print(f"    → {'SEVERE STRESS' if self.stress_index > 0.8 else 'HIGH STRESS' if self.stress_index > 0.6 else 'MODERATE STRESS' if self.stress_index > 0.4 else 'LOW STRESS'}")

        wellbeing = (self.dopamine * 0.4 + self.serotonin * 0.4 - self.cortisol * 0.2)
        print(f"  • WELLBEING INDEX: {wellbeing:.2f}")
        print(f"    → {'High wellbeing' if wellbeing > 0.6 else 'Moderate wellbeing' if wellbeing > 0.4 else 'Low wellbeing'}")

        # ═════════════════════════════════════════════════════════════
        # LAYER 6: CULTURAL & SOCIAL FACTORS (Display Rules)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(6, "CULTURAL & SOCIAL FACTORS (Display Rules)")

        display_rule = self.display_rules.get(emotion, 1.0)
        detected_intensity = ekf_state['intensity']
        expressed_intensity = detected_intensity * display_rule
        suppression = detected_intensity - expressed_intensity

        print(f"\nCultural Context: {self.culture}")
        print(f"\nDisplay Rules Analysis:")
        print(f"  • Emotion: {emotion.upper()}")
        print(f"  • Display Rule: {display_rule:.2f}")
        print(f"    → {'Amplify expression' if display_rule > 1.0 else 'Express freely' if display_rule > 0.8 else 'Moderate suppression' if display_rule > 0.5 else 'Strong suppression' if display_rule > 0.3 else 'Very strong suppression'}")

        print(f"\nExpression Modification:")
        print(f"  • Detected (True) Intensity: {detected_intensity:.2f}")
        print(f"  • Expressed (Shown) Intensity: {expressed_intensity:.2f}")
        print(f"  • Suppression Amount: {suppression:.2f}")
        print(f"    → {suppression/detected_intensity*100:.1f}% of emotion suppressed")

        print(f"\nCultural Appropriateness:")
        appropriateness = display_rule
        print(f"  • Score: {appropriateness:.2f}")
        print(f"  • {'Culturally appropriate to express' if appropriateness > 0.7 else 'Contextually acceptable' if appropriateness > 0.5 else 'Should suppress'}")

        # ═════════════════════════════════════════════════════════════
        # LAYER 5: EMOTION REGULATION (Control Strategies)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(5, "EMOTION REGULATION (Control Strategies)")

        should_regulate = (self.stress_index > 0.70 or expressed_intensity > 0.80 or valence < 0.30)

        print(f"\nRegulation Decision:")
        print(f"  • Stress Index: {self.stress_index:.2f} {'(TRIGGER: >0.70)' if self.stress_index > 0.70 else ''}")
        print(f"  • Expressed Intensity: {expressed_intensity:.2f} {'(TRIGGER: >0.80)' if expressed_intensity > 0.80 else ''}")
        print(f"  • Valence: {valence:.2f} {'(TRIGGER: <0.30)' if valence < 0.30 else ''}")
        print(f"  • Should Regulate: {'YES' if should_regulate else 'NO'}")

        if should_regulate:
            self.regulation_active = True
            strategy = REGULATION_STRATEGIES[self.regulation_strategy]

            print(f"\nRegulation Strategy: {strategy['name']}")
            print(f"  • Effectiveness: {strategy['effectiveness']:.2f}")
            print(f"  • Effort Required: {strategy['effort']:.2f}")

            regulation_effect = strategy['effectiveness'] * 0.2
            old_valence = valence
            old_arousal = arousal

            if valence < 0.50:
                valence += regulation_effect
            arousal *= (1 - regulation_effect * 0.5)
            self.stress_index *= (1 - regulation_effect)

            print(f"\nRegulation Effects:")
            print(f"  • Valence: {old_valence:.2f} → {valence:.2f} (change: {'+' if valence > old_valence else ''}{(valence-old_valence):.3f})")
            print(f"  • Arousal: {old_arousal:.2f} → {arousal:.2f} (change: {(arousal-old_arousal):.3f})")
            print(f"  • Stress: Reduced by {regulation_effect*100:.1f}%")

            self.regulation_success_rate = strategy['effectiveness']
            print(f"  • Success Rate: {self.regulation_success_rate:.2f}")
        else:
            self.regulation_active = False
            self.regulation_success_rate = 0.0
            print(f"\nNo regulation needed - emotion within acceptable range")

        # ═════════════════════════════════════════════════════════════
        # LAYER 4: OPPONENT PROCESS THEORY (Emotion Rebounds)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(4, "OPPONENT PROCESS THEORY (Emotion Rebounds)")

        self.time_in_emotion = timestamp - self.episode_start_time if self.current_episode else 0
        self.opponent_strength = min(0.8, self.time_in_emotion * 0.1)
        self.opponent_emotion = OPPONENT_EMOTIONS.get(emotion, 'neutral')

        print(f"\nOpponent Process Analysis (Solomon & Corbit, 1974):")
        print(f"  • Current Emotion: {emotion.upper()}")
        print(f"  • Time in Emotion: {self.time_in_emotion:.2f}s")
        print(f"  • Opponent Emotion: {self.opponent_emotion.upper()}")
        print(f"  • Opponent Strength: {self.opponent_strength:.2f}")
        print(f"    → {'No opponent yet' if self.opponent_strength < 0.1 else 'Weak opponent building' if self.opponent_strength < 0.3 else 'Moderate opponent' if self.opponent_strength < 0.6 else 'Strong opponent (rebound likely)'}")

        opponent_vad = VAD_MAPPING[self.opponent_emotion]
        predicted_rebound_valence = opponent_vad['valence'] * self.opponent_strength

        print(f"\nPredicted Rebound:")
        print(f"  • After {emotion}, expect {self.opponent_emotion}")
        print(f"  • Rebound Valence: {predicted_rebound_valence:.2f}")
        print(f"  • Explanation: {'Prolonged emotion builds opponent process that will manifest when emotion ends' if self.opponent_strength > 0.4 else 'Brief emotion, minimal rebound expected'}")

        # ═════════════════════════════════════════════════════════════
        # LAYER 8: MEMORY & MOOD (Emotional Background)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(8, "MEMORY & MOOD (Emotional Background)")

        # Add to memory
        self.emotional_memory.append({
            'emotion': emotion,
            'valence': valence,
            'timestamp': timestamp,
            'intensity': detected_intensity
        })

        print(f"\nEmotional Memory:")
        print(f"  • Total Memories Stored: {len(self.emotional_memory)}")
        print(f"  • Latest Memory: {emotion.upper()} (valence={valence:.2f}) at t={timestamp:.2f}s")

        # Update mood
        old_current_mood = self.current_mood
        mood_change = (valence - self.current_mood) * (1 - self.emotional_inertia) * 0.1
        self.current_mood += mood_change
        self.current_mood = np.clip(self.current_mood, 0, 1)

        old_baseline = self.baseline_mood
        baseline_drift = (self.current_mood - self.baseline_mood) * 0.001
        self.baseline_mood += baseline_drift
        self.baseline_mood = np.clip(self.baseline_mood, 0, 1)

        print(f"\nMood Dynamics:")
        print(f"  • Current Mood (State):")
        print(f"    → Was: {old_current_mood:.3f}")
        print(f"    → Now: {self.current_mood:.3f}")
        print(f"    → Change: {mood_change:+.4f}")

        print(f"  • Baseline Mood (Trait):")
        print(f"    → Was: {old_baseline:.3f}")
        print(f"    → Now: {self.baseline_mood:.3f}")
        print(f"    → Drift: {baseline_drift:+.6f} (very slow)")

        print(f"  • Emotional Inertia: {self.emotional_inertia:.2f}")
        print(f"    → {'High (emotions sticky/resistant)' if self.emotional_inertia > 0.6 else 'Moderate' if self.emotional_inertia > 0.4 else 'Low (emotions adaptive)'}")

        divergence = abs(self.current_mood - self.baseline_mood)
        print(f"  • State-Trait Divergence: {divergence:.3f}")
        print(f"    → {'Typical emotional state' if divergence < 0.1 else 'Moderate deviation' if divergence < 0.2 else 'Significant deviation from baseline'}")

        # ═════════════════════════════════════════════════════════════
        # LAYER 2: CHRONOMETRY (Temporal Dynamics)
        # ═════════════════════════════════════════════════════════════
        self.print_layer_header(2, "CHRONOMETRY (Temporal Dynamics)")

        if self.current_episode != emotion:
            if self.current_episode is not None:
                duration = timestamp - self.episode_start_time
                print(f"\nEpisode Finalized:")
                print(f"  • Emotion: {self.current_episode.upper()}")
                print(f"  • Start Time: {self.episode_start_time:.2f}s")
                print(f"  • End Time: {timestamp:.2f}s")
                print(f"  • Duration: {duration:.2f}s")
                print(f"  • Peak Intensity: {self.peak_intensity:.2f}")

                episode_data = {
                    'emotion': self.current_episode,
                    'start_time': self.episode_start_time,
                    'end_time': timestamp,
                    'duration': duration,
                    'peak_intensity': self.peak_intensity
                }
                self.emotion_episodes.append(episode_data)

            print(f"\nNew Episode Started:")
            print(f"  • Emotion: {emotion.upper()}")
            print(f"  • Start Time: {timestamp:.2f}s")
            print(f"  • Initial Intensity: {detected_intensity:.2f}")

            self.current_episode = emotion
            self.episode_start_time = timestamp
            self.peak_intensity = detected_intensity
        else:
            self.peak_intensity = max(self.peak_intensity, detected_intensity)
            episode_duration = timestamp - self.episode_start_time
            print(f"\nOngoing Episode:")
            print(f"  • Emotion: {emotion.upper()}")
            print(f"  • Duration So Far: {episode_duration:.2f}s")
            print(f"  • Current Intensity: {detected_intensity:.2f}")
            print(f"  • Peak Intensity: {self.peak_intensity:.2f}")

        print("\n" + "="*80)
        print("END OF EVOLUTION LOOP - All 9 Layers Processed")
        print("="*80 + "\n")


# ===================== MAIN SYSTEM =====================
class VerboseUnifiedSystem:
    """Complete system with verbose detailed output."""

    def __init__(self):
        print("\n" + "="*80)
        print("VERBOSE DETAILED EMOTION SYSTEM - ALL 9 LAYERS")
        print("="*80)
        print("\nInitializing system with complete detailed output...")
        print("Warning: Output will be extensive! Perfect for analysis.\n")

        try:
            self.yolo_model = YOLO('yolov8n-face.pt')
        except:
            self.yolo_model = YOLO('yolov8n.pt')

        self.engine = VerboseEmotionEngine()
        self.emotion_history = deque(maxlen=5)

        print("[INFO] System ready!\n")

    def detect_faces_yolo(self, frame):
        results = self.yolo_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        faces = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                faces.append((int(x1), int(y1), int(x2), int(y2)))
        return faces

    def detect_emotion_deepface(self, face_img):
        try:
            result = DeepFace.analyze(face_img, actions=['emotion'], 
                                     enforce_detection=False, detector_backend='opencv', silent=True)
            if isinstance(result, list):
                result = result[0]
            emotion = result['dominant_emotion']
            confidence = result['emotion'][emotion] / 100.0
            return emotion, confidence
        except:
            return 'neutral', 0.5

    def run_detection(self, source=0):
        print("[INFO] Starting emotion detection...\n")
        print("="*80)
        print("DETAILED OUTPUT MODE: All 9 layers will print complete information")
        print("="*80)

        # Determine source type
        if isinstance(source, str):
            print(f"[INFO] Opening video URL: {source}")
        else:
            print(f"[INFO] Opening webcam (device {source})")

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video source: {source}")
            return

        start_time = time.time()
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            elapsed = time.time() - start_time
            if elapsed >= CAPTURE_DURATION:
                break

            if frame_idx % FRAME_SKIP == 0:
                faces = self.detect_faces_yolo(frame)

                for (x1, y1, x2, y2) in faces:
                    face_img = frame[y1:y2, x1:x2]
                    if face_img.shape[0] >= 30 and face_img.shape[1] >= 30:
                        emotion, conf = self.detect_emotion_deepface(face_img)

                        # Run verbose evolution loop
                        self.engine.run_verbose_evolution_loop(emotion, conf, elapsed)

                        # Draw on frame
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"{emotion.upper()}", 
                                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            cv2.imshow('Verbose Detailed System', frame)
            frame_idx += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        self.generate_comprehensive_report()

    def generate_final_summary(self):
        print("\n\n" + "="*80)
        print("FINAL SUMMARY - ALL EMOTION EPISODES")
        print("="*80)

        if self.engine.emotion_episodes:
            df = pd.DataFrame(self.engine.emotion_episodes)
            df.to_csv('verbose_detailed_output.csv', index=False)

            print(f"\nTotal Episodes Detected: {len(self.engine.emotion_episodes)}")
            print(f"\nEpisode Details:")
            print(df.to_string(index=False))
            print(f"\n[INFO] Saved to: verbose_detailed_output.csv")

        print(f"\nFinal System State:")
        print(f"  • Baseline Mood: {self.engine.baseline_mood:.3f}")
        print(f"  • Current Mood: {self.engine.current_mood:.3f}")
        print(f"  • Emotional Memories: {len(self.engine.emotional_memory)}")
        print(f"  • Total Frames Processed: {self.engine.frame_count}")

        print("\n" + "="*80)
        print("VERBOSE DETAILED ANALYSIS COMPLETE")
        print("="*80 + "\n")

    def generate_comprehensive_report(self):
        """
        Generate a comprehensive HTML report organizing all output from the 9 layers.
        """
        print("\n\n" + "="*80)
        print("GENERATING COMPREHENSIVE REPORT")
        print("="*80)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_dir = f"emotion_report_{timestamp}"
        os.makedirs(report_dir, exist_ok=True)

        # Call the original summary first
        self.generate_final_summary()

        # Generate HTML report
        html_file = os.path.join(report_dir, "emotion_analysis_report.html")
        self._create_html_report(html_file, timestamp)

        # Generate summary statistics
        stats_file = os.path.join(report_dir, "summary_statistics.csv")
        self._generate_statistics(stats_file)

        # Generate layer-by-layer analysis
        layers_file = os.path.join(report_dir, "layer_analysis.txt")
        self._generate_layer_analysis(layers_file)

        # Copy visualization if exists
        if os.path.exists('emotion_visualization.png'):
            import shutil
            shutil.copy('emotion_visualization.png', os.path.join(report_dir, 'emotion_visualization.png'))

        # Copy CSV if exists
        if os.path.exists('verbose_detailed_output.csv'):
            import shutil
            shutil.copy('verbose_detailed_output.csv', os.path.join(report_dir, 'emotion_episodes.csv'))

        print(f"\n[SUCCESS] Comprehensive report generated!")
        print(f"[INFO] Report directory: {report_dir}")
        print(f"[INFO] Main report: {html_file}")
        print("\n" + "="*80 + "\n")

    def _create_html_report(self, filename, timestamp):
        """Create detailed HTML report."""
        
        # Calculate statistics
        total_episodes = len(self.engine.emotion_episodes)
        emotion_counts = {}
        total_duration = 0
        
        if self.engine.emotion_episodes:
            df = pd.DataFrame(self.engine.emotion_episodes)
            emotion_counts = df['emotion'].value_counts().to_dict()
            total_duration = df['duration'].sum()
            avg_intensity = df['peak_intensity'].mean()
            dominant_emotion = df['emotion'].mode()[0] if len(df) > 0 else 'N/A'
        else:
            avg_intensity = 0
            dominant_emotion = 'N/A'

        # Calculate system metrics
        wellbeing = (self.engine.dopamine * 0.4 + self.engine.serotonin * 0.4 - self.engine.cortisol * 0.2)
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Emotion Analysis Report - {timestamp}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .header .subtitle {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        .header .timestamp {{
            margin-top: 15px;
            font-size: 0.9em;
            opacity: 0.8;
        }}
        .section {{
            padding: 30px 40px;
            border-bottom: 2px solid #f0f0f0;
        }}
        .section:last-child {{
            border-bottom: none;
        }}
        .section-title {{
            font-size: 1.8em;
            color: #667eea;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .card {{
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s;
        }}
        .card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0,0,0,0.15);
        }}
        .card-title {{
            font-size: 0.9em;
            color: #666;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 10px;
        }}
        .card-value {{
            font-size: 2.5em;
            font-weight: bold;
            color: #667eea;
        }}
        .card-description {{
            margin-top: 10px;
            font-size: 0.9em;
            color: #777;
        }}
        .layer-card {{
            background: white;
            border-left: 5px solid #667eea;
            padding: 20px;
            margin-bottom: 15px;
            border-radius: 10px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
        }}
        .layer-number {{
            display: inline-block;
            background: #667eea;
            color: white;
            width: 40px;
            height: 40px;
            line-height: 40px;
            text-align: center;
            border-radius: 50%;
            font-weight: bold;
            margin-right: 15px;
        }}
        .layer-title {{
            font-size: 1.3em;
            color: #333;
            margin-bottom: 10px;
        }}
        .layer-content {{
            margin-left: 55px;
            color: #666;
            line-height: 1.6;
        }}
        .metric-row {{
            display: flex;
            justify-content: space-between;
            padding: 12px;
            background: #f9f9f9;
            margin: 5px 0;
            border-radius: 8px;
        }}
        .metric-label {{
            font-weight: 600;
            color: #555;
        }}
        .metric-value {{
            color: #667eea;
            font-weight: bold;
        }}
        .progress-bar {{
            width: 100%;
            height: 30px;
            background: #e0e0e0;
            border-radius: 15px;
            overflow: hidden;
            margin-top: 10px;
        }}
        .progress-fill {{
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            transition: width 0.3s;
        }}
        .emotion-badge {{
            display: inline-block;
            padding: 8px 16px;
            border-radius: 20px;
            margin: 5px;
            font-weight: 600;
            font-size: 0.9em;
        }}
        .badge-happy {{ background: #FFD700; color: #333; }}
        .badge-sad {{ background: #4682B4; color: white; }}
        .badge-angry {{ background: #DC143C; color: white; }}
        .badge-fear {{ background: #9370DB; color: white; }}
        .badge-surprise {{ background: #FFA500; color: white; }}
        .badge-disgust {{ background: #556B2F; color: white; }}
        .badge-neutral {{ background: #A9A9A9; color: white; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background: #667eea;
            color: white;
            font-weight: 600;
        }}
        tr:hover {{
            background: #f5f5f5;
        }}
        .status-excellent {{ color: #28a745; font-weight: bold; }}
        .status-good {{ color: #17a2b8; font-weight: bold; }}
        .status-warning {{ color: #ffc107; font-weight: bold; }}
        .status-poor {{ color: #dc3545; font-weight: bold; }}
        .footer {{
            background: #f5f7fa;
            padding: 30px;
            text-align: center;
            color: #666;
        }}
        .img-container {{
            text-align: center;
            margin: 20px 0;
        }}
        .img-container img {{
            max-width: 100%;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <h1>🧠 Emotion Analysis Report</h1>
            <div class="subtitle">Complete 9-Layer Emotion Intelligence System</div>
            <div class="timestamp">Generated: {timestamp}</div>
        </div>

        <!-- Executive Summary -->
        <div class="section">
            <h2 class="section-title">📊 Executive Summary</h2>
            <div class="grid">
                <div class="card">
                    <div class="card-title">Total Episodes</div>
                    <div class="card-value">{total_episodes}</div>
                    <div class="card-description">Emotion episodes detected</div>
                </div>
                <div class="card">
                    <div class="card-title">Dominant Emotion</div>
                    <div class="card-value">{dominant_emotion.upper()}</div>
                    <div class="card-description">Most frequent emotion</div>
                </div>
                <div class="card">
                    <div class="card-title">Total Duration</div>
                    <div class="card-value">{total_duration:.1f}s</div>
                    <div class="card-description">Cumulative emotion time</div>
                </div>
                <div class="card">
                    <div class="card-title">Avg Intensity</div>
                    <div class="card-value">{avg_intensity:.2f}</div>
                    <div class="card-description">Mean peak intensity</div>
                </div>
                <div class="card">
                    <div class="card-title">Wellbeing Index</div>
                    <div class="card-value">{wellbeing:.2f}</div>
                    <div class="card-description">Overall wellbeing score</div>
                </div>
                <div class="card">
                    <div class="card-title">Stress Level</div>
                    <div class="card-value">{self.engine.stress_index:.2f}</div>
                    <div class="card-description">Current stress index</div>
                </div>
            </div>
        </div>

        <!-- Emotion Distribution -->
        <div class="section">
            <h2 class="section-title">🎭 Emotion Distribution</h2>
            <div>
"""
        # Add emotion badges
        for emotion, count in emotion_counts.items():
            percentage = (count / total_episodes * 100) if total_episodes > 0 else 0
            badge_class = f"badge-{emotion}"
            html_content += f"                <span class=\"emotion-badge {badge_class}\">{emotion.upper()}: {count} ({percentage:.1f}%)</span>\n"

        html_content += """
            </div>
        </div>

        <!-- 9 Layers Analysis -->
        <div class="section">
            <h2 class="section-title">🔬 9-Layer System Analysis</h2>
            
            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">1</span>
                    VAD Dimensional Model
                </div>
                <div class="layer-content">
"""
        # Layer 1 - VAD Model
        if self.engine.emotional_memory:
            last_memory = self.engine.emotional_memory[-1]
            html_content += f"""
                    <div class="metric-row">
                        <span class="metric-label">Valence (Pleasure):</span>
                        <span class="metric-value">{last_memory['valence']:.3f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {last_memory['valence']*100}%">{last_memory['valence']:.2f}</div>
                    </div>
"""

        html_content += f"""
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">2</span>
                    Emotion Chronometry
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Total Episodes:</span>
                        <span class="metric-value">{total_episodes}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Average Episode Duration:</span>
                        <span class="metric-value">{(total_duration/total_episodes if total_episodes > 0 else 0):.2f}s</span>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">3</span>
                    Cognitive Appraisal Theory
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Novelty:</span>
                        <span class="metric-value">{self.engine.appraisal_scores['novelty']:.2f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Pleasantness:</span>
                        <span class="metric-value">{self.engine.appraisal_scores['pleasantness']:.2f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Goal Relevance:</span>
                        <span class="metric-value">{self.engine.appraisal_scores['goal_relevance']:.2f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Coping Potential:</span>
                        <span class="metric-value">{self.engine.appraisal_scores['coping_potential']:.2f}</span>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">4</span>
                    Opponent Process Theory
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Current Opponent:</span>
                        <span class="metric-value">{self.engine.opponent_emotion.upper() if self.engine.opponent_emotion else 'N/A'}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Opponent Strength:</span>
                        <span class="metric-value">{self.engine.opponent_strength:.2f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {self.engine.opponent_strength*100}%">{self.engine.opponent_strength:.2f}</div>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">5</span>
                    Emotion Regulation
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Regulation Active:</span>
                        <span class="metric-value">{'YES' if self.engine.regulation_active else 'NO'}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Strategy:</span>
                        <span class="metric-value">{self.engine.regulation_strategy.upper()}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Success Rate:</span>
                        <span class="metric-value">{self.engine.regulation_success_rate:.2f}</span>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">6</span>
                    Cultural & Social Factors
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Cultural Context:</span>
                        <span class="metric-value">{self.engine.culture}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Display Rules Applied:</span>
                        <span class="metric-value">Yes</span>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">7</span>
                    Biopsychological Inputs
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Cortisol (Stress):</span>
                        <span class="metric-value">{self.engine.cortisol:.3f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {self.engine.cortisol*100}%; background: {'#dc3545' if self.engine.cortisol > 0.7 else 'linear-gradient(90deg, #667eea 0%, #764ba2 100%)'}">{self.engine.cortisol:.2f}</div>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Dopamine (Reward):</span>
                        <span class="metric-value">{self.engine.dopamine:.3f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {self.engine.dopamine*100}%">{self.engine.dopamine:.2f}</div>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Serotonin (Mood):</span>
                        <span class="metric-value">{self.engine.serotonin:.3f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {self.engine.serotonin*100}%">{self.engine.serotonin:.2f}</div>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Heart Rate Index:</span>
                        <span class="metric-value">{self.engine.heart_rate:.2f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Muscle Tension:</span>
                        <span class="metric-value">{self.engine.muscle_tension:.2f}</span>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">8</span>
                    Memory & Mood
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Baseline Mood:</span>
                        <span class="metric-value">{self.engine.baseline_mood:.3f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {self.engine.baseline_mood*100}%">{self.engine.baseline_mood:.2f}</div>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Current Mood:</span>
                        <span class="metric-value">{self.engine.current_mood:.3f}</span>
                    </div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: {self.engine.current_mood*100}%">{self.engine.current_mood:.2f}</div>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Emotional Memories:</span>
                        <span class="metric-value">{len(self.engine.emotional_memory)}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Emotional Inertia:</span>
                        <span class="metric-value">{self.engine.emotional_inertia:.2f}</span>
                    </div>
                </div>
            </div>

            <div class="layer-card">
                <div class="layer-title">
                    <span class="layer-number">9</span>
                    Extended Kalman Filter (Uncertainty)
                </div>
                <div class="layer-content">
                    <div class="metric-row">
                        <span class="metric-label">Total Uncertainty:</span>
                        <span class="metric-value">{self.engine.ekf.total_uncertainty:.3f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Aleatoric Uncertainty:</span>
                        <span class="metric-value">{self.engine.ekf.aleatoric_uncertainty:.3f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Epistemic Uncertainty:</span>
                        <span class="metric-value">{self.engine.ekf.epistemic_uncertainty:.3f}</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Prediction Confidence:</span>
                        <span class="metric-value">{self.engine.ekf.prediction_confidence:.3f}</span>
                    </div>
                </div>
            </div>
        </div>

        <!-- Episode Timeline -->
        <div class="section">
            <h2 class="section-title">⏱️ Episode Timeline</h2>
"""
        
        if self.engine.emotion_episodes:
            html_content += """            <table>
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Emotion</th>
                        <th>Start Time</th>
                        <th>End Time</th>
                        <th>Duration</th>
                        <th>Peak Intensity</th>
                    </tr>
                </thead>
                <tbody>
"""
            for idx, episode in enumerate(self.engine.emotion_episodes, 1):
                html_content += f"""
                    <tr>
                        <td>{idx}</td>
                        <td><span class="emotion-badge badge-{episode['emotion']}">{episode['emotion'].upper()}</span></td>
                        <td>{episode['start_time']:.2f}s</td>
                        <td>{episode['end_time']:.2f}s</td>
                        <td>{episode['duration']:.2f}s</td>
                        <td>{episode['peak_intensity']:.2f}</td>
                    </tr>
"""
            html_content += """                </tbody>
            </table>
"""
        else:
            html_content += "            <p>No episodes detected.</p>\n"

        html_content += f"""
        </div>

        <!-- System Performance -->
        <div class="section">
            <h2 class="section-title">⚡ System Performance</h2>
            <div class="metric-row">
                <span class="metric-label">Total Frames Processed:</span>
                <span class="metric-value">{self.engine.frame_count}</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">Detection Confidence:</span>
                <span class="metric-value">{self.engine.ekf.prediction_confidence:.2%}</span>
            </div>
            <div class="metric-row">
                <span class="metric-label">System Status:</span>
                <span class="metric-value status-excellent">OPERATIONAL</span>
            </div>
        </div>

        <!-- Visualization -->
        <div class="section">
            <h2 class="section-title">📈 Visualization</h2>
            <div class="img-container">
"""
        if os.path.exists('emotion_visualization.png'):
            html_content += '                <img src="emotion_visualization.png" alt="Emotion Visualization">\n'
        else:
            html_content += '                <p>Visualization not available. Run the visualization module to generate charts.</p>\n'

        html_content += """
            </div>
        </div>

        <!-- Footer -->
        <div class="footer">
            <p><strong>Complete Unified Emotion Intelligence System</strong></p>
            <p>9-Layer Emotion Analysis Framework | Powered by Deep Learning & Cognitive Science</p>
            <p style="margin-top: 10px; font-size: 0.9em;">Generated by VerboseUnifiedSystem | All Rights Reserved</p>
        </div>
    </div>
</body>
</html>
"""

        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"[INFO] HTML report created: {filename}")

    def _generate_statistics(self, filename):
        """Generate summary statistics CSV."""
        stats_data = {
            'Metric': [
                'Total Episodes',
                'Total Duration (s)',
                'Average Intensity',
                'Baseline Mood',
                'Current Mood',
                'Stress Index',
                'Wellbeing Index',
                'Cortisol Level',
                'Dopamine Level',
                'Serotonin Level',
                'Heart Rate Index',
                'Muscle Tension',
                'Emotional Memories',
                'Frames Processed',
                'Prediction Confidence'
            ],
            'Value': [
                len(self.engine.emotion_episodes),
                sum(ep['duration'] for ep in self.engine.emotion_episodes) if self.engine.emotion_episodes else 0,
                np.mean([ep['peak_intensity'] for ep in self.engine.emotion_episodes]) if self.engine.emotion_episodes else 0,
                self.engine.baseline_mood,
                self.engine.current_mood,
                self.engine.stress_index,
                (self.engine.dopamine * 0.4 + self.engine.serotonin * 0.4 - self.engine.cortisol * 0.2),
                self.engine.cortisol,
                self.engine.dopamine,
                self.engine.serotonin,
                self.engine.heart_rate,
                self.engine.muscle_tension,
                len(self.engine.emotional_memory),
                self.engine.frame_count,
                self.engine.ekf.prediction_confidence
            ]
        }
        
        df_stats = pd.DataFrame(stats_data)
        df_stats.to_csv(filename, index=False)
        print(f"[INFO] Statistics CSV created: {filename}")

    def _generate_layer_analysis(self, filename):
        """Generate detailed layer-by-layer text analysis."""
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("DETAILED 9-LAYER SYSTEM ANALYSIS\n")
            f.write("="*80 + "\n\n")
            
            f.write("LAYER 1: VAD DIMENSIONAL MODEL\n")
            f.write("-" * 80 + "\n")
            if self.engine.emotional_memory:
                last_memory = self.engine.emotional_memory[-1]
                f.write(f"Latest Valence: {last_memory['valence']:.3f}\n")
                f.write(f"Latest Intensity: {last_memory['intensity']:.3f}\n")
            f.write("\n")
            
            f.write("LAYER 2: EMOTION CHRONOMETRY\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Episodes: {len(self.engine.emotion_episodes)}\n")
            if self.engine.emotion_episodes:
                total_dur = sum(ep['duration'] for ep in self.engine.emotion_episodes)
                f.write(f"Total Duration: {total_dur:.2f}s\n")
                f.write(f"Average Duration: {total_dur/len(self.engine.emotion_episodes):.2f}s\n")
            f.write("\n")
            
            f.write("LAYER 3: COGNITIVE APPRAISAL\n")
            f.write("-" * 80 + "\n")
            for key, value in self.engine.appraisal_scores.items():
                f.write(f"{key.replace('_', ' ').title()}: {value:.3f}\n")
            f.write("\n")
            
            f.write("LAYER 4: OPPONENT PROCESS THEORY\n")
            f.write("-" * 80 + "\n")
            f.write(f"Opponent Emotion: {self.engine.opponent_emotion}\n")
            f.write(f"Opponent Strength: {self.engine.opponent_strength:.3f}\n")
            f.write("\n")
            
            f.write("LAYER 5: EMOTION REGULATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Active: {self.engine.regulation_active}\n")
            f.write(f"Strategy: {self.engine.regulation_strategy}\n")
            f.write(f"Success Rate: {self.engine.regulation_success_rate:.3f}\n")
            f.write("\n")
            
            f.write("LAYER 6: CULTURAL & SOCIAL FACTORS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Culture: {self.engine.culture}\n")
            f.write("\n")
            
            f.write("LAYER 7: BIOPSYCHOLOGICAL INPUTS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Cortisol: {self.engine.cortisol:.3f}\n")
            f.write(f"Dopamine: {self.engine.dopamine:.3f}\n")
            f.write(f"Serotonin: {self.engine.serotonin:.3f}\n")
            f.write(f"Heart Rate: {self.engine.heart_rate:.3f}\n")
            f.write(f"Muscle Tension: {self.engine.muscle_tension:.3f}\n")
            f.write(f"Stress Index: {self.engine.stress_index:.3f}\n")
            f.write("\n")
            
            f.write("LAYER 8: MEMORY & MOOD\n")
            f.write("-" * 80 + "\n")
            f.write(f"Baseline Mood: {self.engine.baseline_mood:.3f}\n")
            f.write(f"Current Mood: {self.engine.current_mood:.3f}\n")
            f.write(f"Emotional Memories: {len(self.engine.emotional_memory)}\n")
            f.write(f"Emotional Inertia: {self.engine.emotional_inertia:.3f}\n")
            f.write("\n")
            
            f.write("LAYER 9: EXTENDED KALMAN FILTER\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Uncertainty: {self.engine.ekf.total_uncertainty:.3f}\n")
            f.write(f"Aleatoric Uncertainty: {self.engine.ekf.aleatoric_uncertainty:.3f}\n")
            f.write(f"Epistemic Uncertainty: {self.engine.ekf.epistemic_uncertainty:.3f}\n")
            f.write(f"Prediction Confidence: {self.engine.ekf.prediction_confidence:.3f}\n")
            f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("END OF LAYER ANALYSIS\n")
            f.write("="*80 + "\n")
        
        print(f"[INFO] Layer analysis text file created: {filename}")



# ===================== VISUALIZATION MODULE =====================
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for display
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.patches as mpatches

class EmotionVisualizer:
    """
    Visualization system for emotion series, cognitive reasoning, and visual representation.
    """

    def __init__(self):
        self.fig = None
        self.emotion_colors = {
            'happy': '#FFD700',    # Gold
            'sad': '#4682B4',      # Steel Blue
            'angry': '#DC143C',    # Crimson
            'fear': '#9370DB',     # Medium Purple
            'surprise': '#FFA500', # Orange
            'disgust': '#556B2F',  # Dark Olive Green
            'neutral': '#A9A9A9'   # Dark Gray
        }

    def create_comprehensive_visualization(self, engine, episodes):
        """
        Create comprehensive visualization with 3 panels:
        1. Emotion Timeline (Series of Emotions)
        2. Cognitive Reasoning Chain
        3. VAD Space + Biopsychological State
        """
        if not episodes:
            print("[WARNING] No episodes to visualize")
            return

        # Create figure with 3 subplots
        self.fig = plt.figure(figsize=(18, 12))
        gs = self.fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # Panel 1: Emotion Timeline (top, full width)
        ax1 = self.fig.add_subplot(gs[0, :])
        self._plot_emotion_timeline(ax1, episodes)

        # Panel 2: Cognitive Reasoning Chain (middle left)
        ax2 = self.fig.add_subplot(gs[1, 0])
        self._plot_cognitive_reasoning(ax2, episodes, engine)

        # Panel 3: VAD Space (middle right)
        ax3 = self.fig.add_subplot(gs[1, 1], projection='3d')
        self._plot_vad_space_3d(ax3, episodes)

        # Panel 4: Biopsychological State (bottom left)
        ax4 = self.fig.add_subplot(gs[2, 0])
        self._plot_biopsych_state(ax4, engine)

        # Panel 5: Evolution Summary (bottom right)
        ax5 = self.fig.add_subplot(gs[2, 1])
        self._plot_evolution_summary(ax5, episodes, engine)

        plt.suptitle('COMPLETE UNIFIED EMOTION INTELLIGENCE SYSTEM\nAll 9 Layers Visualization', 
                     fontsize=16, fontweight='bold', y=0.995)

        plt.show(block=False)
        plt.pause(0.1)

        # Save figure
        self.fig.savefig('emotion_visualization.png', dpi=300, bbox_inches='tight')
        print("\n[INFO] Visualization saved to: emotion_visualization.png")

    def _plot_emotion_timeline(self, ax, episodes):
        """Panel 1: Emotion Series Timeline"""
        ax.set_title('EMOTION TIMELINE - Series of Emotions Over Time', 
                    fontsize=12, fontweight='bold', pad=10)

        # Plot emotion episodes as horizontal bars
        y_pos = 0
        for episode in episodes:
            emotion = episode['emotion']
            start = episode['start_time']
            duration = episode['duration']
            intensity = episode.get('peak_intensity', 0.5)

            color = self.emotion_colors.get(emotion, '#808080')

            # Draw rectangle for episode
            rect = FancyBboxPatch((start, y_pos), duration, intensity,
                                 boxstyle="round,pad=0.02", 
                                 facecolor=color, edgecolor='black', 
                                 linewidth=1.5, alpha=0.8)
            ax.add_patch(rect)

            # Add emotion label
            label_x = start + duration/2
            label_y = y_pos + intensity/2
            ax.text(label_x, label_y, emotion.upper(), 
                   ha='center', va='center', fontsize=9, 
                   fontweight='bold', color='white',
                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.3))

            # Add duration label
            ax.text(start + duration + 0.1, y_pos + intensity/2, 
                   f'{duration:.1f}s', fontsize=8, va='center')

        ax.set_xlabel('Time (seconds)', fontsize=10, fontweight='bold')
        ax.set_ylabel('Intensity', fontsize=10, fontweight='bold')
        ax.set_ylim(-0.1, 1.2)
        ax.set_xlim(-0.5, max([e['start_time'] + e['duration'] for e in episodes]) + 1)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add legend
        legend_elements = [mpatches.Patch(facecolor=self.emotion_colors[e], 
                                         edgecolor='black', label=e.upper())
                          for e in set([ep['emotion'] for ep in episodes])]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    def _plot_cognitive_reasoning(self, ax, episodes, engine):
        """Panel 2: Cognitive Reasoning Chain"""
        ax.set_title('COGNITIVE REASONING CHAIN\n(Appraisal → Regulation → Outcome)', 
                    fontsize=11, fontweight='bold', pad=10)
        ax.axis('off')

        if not episodes:
            return

        # Use the last episode for detailed reasoning
        last_episode = episodes[-1]
        emotion = last_episode['emotion']

        # Create reasoning chain flowchart
        y_start = 0.95
        box_height = 0.12
        y_spacing = 0.15

        # Box 1: Observation
        y = y_start
        self._draw_reasoning_box(ax, 0.1, y, 0.8, box_height, 
                                'OBSERVATION', 
                                f"Detected: {emotion.upper()}\n"
                                f"Intensity: {last_episode.get('peak_intensity', 0.5):.2f}",
                                '#E6F3FF')

        # Arrow
        ax.arrow(0.5, y - 0.02, 0, -0.08, head_width=0.03, head_length=0.02, 
                fc='black', ec='black', lw=2)

        # Box 2: Appraisal
        y -= y_spacing
        appraisal_text = f"Novelty: {engine.appraisal_scores['novelty']:.2f}\n"
        appraisal_text += f"Pleasantness: {engine.appraisal_scores['pleasantness']:.2f}\n"
        appraisal_text += f"Coping: {engine.appraisal_scores['coping_potential']:.2f}"
        self._draw_reasoning_box(ax, 0.1, y, 0.8, box_height,
                                'APPRAISAL (Why?)',
                                appraisal_text,
                                '#FFF4E6')

        # Arrow
        ax.arrow(0.5, y - 0.02, 0, -0.08, head_width=0.03, head_length=0.02,
                fc='black', ec='black', lw=2)

        # Box 3: Body Response
        y -= y_spacing
        biopsych_text = f"Cortisol: {engine.cortisol:.2f}\n"
        biopsych_text += f"Stress: {engine.stress_index:.2f}\n"
        biopsych_text += f"Heart Rate: {engine.heart_rate:.2f}"
        self._draw_reasoning_box(ax, 0.1, y, 0.8, box_height,
                                'BODY RESPONSE',
                                biopsych_text,
                                '#FFE6E6')

        # Arrow
        ax.arrow(0.5, y - 0.02, 0, -0.08, head_width=0.03, head_length=0.02,
                fc='black', ec='black', lw=2)

        # Box 4: Regulation
        y -= y_spacing
        reg_text = f"Active: {engine.regulation_active}\n"
        if engine.regulation_active:
            reg_text += f"Strategy: {engine.regulation_strategy}\n"
            reg_text += f"Success: {engine.regulation_success_rate:.2f}"
        else:
            reg_text += "No regulation needed"
        self._draw_reasoning_box(ax, 0.1, y, 0.8, box_height,
                                'REGULATION',
                                reg_text,
                                '#E6FFE6')

        # Arrow
        ax.arrow(0.5, y - 0.02, 0, -0.08, head_width=0.03, head_length=0.02,
                fc='black', ec='black', lw=2)

        # Box 5: Outcome
        y -= y_spacing
        outcome_text = f"Current Mood: {engine.current_mood:.2f}\n"
        outcome_text += f"Baseline: {engine.baseline_mood:.2f}\n"
        outcome_text += f"Opponent: {engine.opponent_emotion}"
        self._draw_reasoning_box(ax, 0.1, y, 0.8, box_height,
                                'OUTCOME',
                                outcome_text,
                                '#F0E6FF')

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    def _draw_reasoning_box(self, ax, x, y, width, height, title, text, color):
        """Helper to draw a reasoning box"""
        rect = FancyBboxPatch((x, y - height), width, height,
                             boxstyle="round,pad=0.01",
                             facecolor=color, edgecolor='black',
                             linewidth=2, alpha=0.9)
        ax.add_patch(rect)

        # Title
        ax.text(x + width/2, y - 0.02, title,
               ha='center', va='top', fontsize=9,
               fontweight='bold')

        # Content
        ax.text(x + width/2, y - height/2 - 0.01, text,
               ha='center', va='center', fontsize=7,
               linespacing=1.5)

    def _plot_vad_space_3d(self, ax, episodes):
        """Panel 3: 3D VAD Space Visualization"""
        ax.set_title('VAD EMOTIONAL SPACE\n(Valence-Arousal-Dominance)', 
                    fontsize=11, fontweight='bold', pad=10)

        # Plot trajectory through VAD space
        valences = []
        arousals = []
        dominances = []
        colors = []

        for episode in episodes:
            emotion = episode['emotion']
            vad = VAD_MAPPING[emotion]
            valences.append(vad['valence'])
            arousals.append(vad['arousal'])
            dominances.append(vad['dominance'])
            colors.append(self.emotion_colors[emotion])

        # Plot points
        for i in range(len(valences)):
            ax.scatter(valences[i], arousals[i], dominances[i],
                      c=colors[i], s=200, alpha=0.8, edgecolors='black', linewidth=2)
            ax.text(valences[i], arousals[i], dominances[i],
                   f"  {episodes[i]['emotion']}", fontsize=7)

        # Plot trajectory line
        if len(valences) > 1:
            ax.plot(valences, arousals, dominances, 'k--', alpha=0.3, linewidth=1)

        ax.set_xlabel('Valence (Pleasure)', fontsize=9, fontweight='bold')
        ax.set_ylabel('Arousal (Activation)', fontsize=9, fontweight='bold')
        ax.set_zlabel('Dominance (Control)', fontsize=9, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)

        # Add reference planes
        ax.plot([0.5, 0.5], [0, 1], [0, 0], 'k:', alpha=0.2)
        ax.plot([0, 1], [0.5, 0.5], [0, 0], 'k:', alpha=0.2)

    def _plot_biopsych_state(self, ax, engine):
        """Panel 4: Biopsychological State"""
        ax.set_title('BIOPSYCHOLOGICAL STATE\n(Hormones & Body)', 
                    fontsize=11, fontweight='bold', pad=10)

        # Hormone levels
        hormones = ['Cortisol', 'Dopamine', 'Serotonin']
        values = [engine.cortisol, engine.dopamine, engine.serotonin]
        colors_h = ['#DC143C', '#FFD700', '#4682B4']

        y_positions = [3, 2, 1]

        for i, (hormone, value, color) in enumerate(zip(hormones, values, colors_h)):
            # Bar
            ax.barh(y_positions[i], value, height=0.6, color=color, alpha=0.7, edgecolor='black', linewidth=1.5)
            # Label
            ax.text(-0.05, y_positions[i], hormone, ha='right', va='center', fontsize=9, fontweight='bold')
            # Value
            ax.text(value + 0.02, y_positions[i], f'{value:.2f}', va='center', fontsize=8)

        # Add stress index as text
        ax.text(0.5, 0.3, f'STRESS INDEX: {engine.stress_index:.2f}',
               ha='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='yellow' if engine.stress_index > 0.6 else 'lightgreen', 
                        alpha=0.7, edgecolor='black', linewidth=2))

        ax.set_xlim(0, 1.1)
        ax.set_ylim(0, 4)
        ax.set_xlabel('Level (0-1)', fontsize=9, fontweight='bold')
        ax.set_yticks([])
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.axvline(0.5, color='black', linestyle=':', alpha=0.3, linewidth=1)

    def _plot_evolution_summary(self, ax, episodes, engine):
        """Panel 5: Evolution Summary Statistics"""
        ax.set_title('EVOLUTION SUMMARY\n(System State)', 
                    fontsize=11, fontweight='bold', pad=10)
        ax.axis('off')

        # Calculate statistics
        total_episodes = len(episodes)
        avg_duration = np.mean([e['duration'] for e in episodes]) if episodes else 0
        emotion_counts = Counter([e['emotion'] for e in episodes])

        # Display text summary
        y = 0.95
        line_height = 0.08

        summary_items = [
            ('Total Episodes', f'{total_episodes}'),
            ('Average Duration', f'{avg_duration:.2f}s'),
            ('Current Mood', f'{engine.current_mood:.2f}'),
            ('Baseline Mood', f'{engine.baseline_mood:.2f}'),
            ('Emotional Inertia', f'{engine.emotional_inertia:.2f}'),
            ('Memories Stored', f'{len(engine.emotional_memory)}'),
            ('EKF Confidence', f'{engine.ekf.prediction_confidence:.2f}'),
            ('Total Uncertainty', f'{engine.ekf.total_uncertainty:.3f}')
        ]

        for label, value in summary_items:
            ax.text(0.05, y, f'{label}:', fontsize=9, fontweight='bold')
            ax.text(0.95, y, value, fontsize=9, ha='right',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
            y -= line_height

        # Emotion distribution
        y -= line_height * 0.5
        ax.text(0.05, y, 'Emotion Distribution:', fontsize=9, fontweight='bold', 
               style='italic')
        y -= line_height * 0.8

        for emotion, count in emotion_counts.most_common():
            percentage = (count / total_episodes) * 100
            color = self.emotion_colors.get(emotion, '#808080')
            ax.text(0.1, y, f'{emotion}: {count} ({percentage:.0f}%)', 
                   fontsize=8,
                   bbox=dict(boxstyle='round', facecolor=color, alpha=0.6))
            y -= line_height * 0.7

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)




# ===================== ADVANCED ANALYTICS MODULE =====================
import seaborn as sns
from scipy import stats
from scipy.signal import savgol_filter
import matplotlib.gridspec as gridspec

class AdvancedEmotionAnalytics:
    """
    Comprehensive analytics system with publication-quality graphs, charts,
    trends, benchmarks, and comparisons.
    """

    def __init__(self):
        self.emotion_colors = {
            'happy': '#FFD700', 'sad': '#4682B4', 'angry': '#DC143C',
            'fear': '#9370DB', 'surprise': '#FFA500', 'disgust': '#556B2F',
            'neutral': '#A9A9A9'
        }
        sns.set_style("whitegrid")
        sns.set_palette("husl")

    def generate_comprehensive_analytics(self, engine, episodes):
        """
        Generate ALL important analytics:
        1. Temporal Trends Analysis
        2. Emotion Distribution & Statistics  
        3. VAD Trajectory & Dynamics
        4. Biopsychological Trends
        5. Regulation Effectiveness
        6. Uncertainty & Confidence Analysis
        7. Mood Dynamics & Inertia
        8. Comparative Benchmarks
        9. Correlation Matrix
        10. Performance Metrics
        """
        if not episodes or len(episodes) < 2:
            print("[WARNING] Insufficient data for analytics (need at least 2 episodes)")
            return

        print("\n[INFO] Generating comprehensive analytics...")

        # Create mega figure with all analytics
        fig = plt.figure(figsize=(24, 20))
        gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.35, wspace=0.35)

        # Row 1: Temporal & Distribution
        ax1 = fig.add_subplot(gs[0, :2])  # Emotion timeline with trends
        ax2 = fig.add_subplot(gs[0, 2])   # Emotion distribution pie
        ax3 = fig.add_subplot(gs[0, 3])   # Duration statistics

        # Row 2: VAD & Biopsych
        ax4 = fig.add_subplot(gs[1, :2])  # VAD dynamics over time
        ax5 = fig.add_subplot(gs[1, 2])   # Hormone trends
        ax6 = fig.add_subplot(gs[1, 3])   # Stress index timeline

        # Row 3: Regulation & Uncertainty
        ax7 = fig.add_subplot(gs[2, :2])  # Regulation effectiveness
        ax8 = fig.add_subplot(gs[2, 2])   # Uncertainty evolution
        ax9 = fig.add_subplot(gs[2, 3])   # Confidence distribution

        # Row 4: Mood & Comparisons
        ax10 = fig.add_subplot(gs[3, :2]) # Mood dynamics
        ax11 = fig.add_subplot(gs[3, 2])  # Benchmark comparison
        ax12 = fig.add_subplot(gs[3, 3])  # Performance metrics

        # Row 5: Correlation & Summary
        ax13 = fig.add_subplot(gs[4, :2]) # Correlation heatmap
        ax14 = fig.add_subplot(gs[4, 2])  # Opponent process analysis
        ax15 = fig.add_subplot(gs[4, 3])  # Summary statistics

        # Generate all plots
        self._plot_temporal_trends(ax1, episodes, engine)
        self._plot_emotion_distribution(ax2, episodes)
        self._plot_duration_statistics(ax3, episodes)
        self._plot_vad_dynamics(ax4, episodes, engine)
        self._plot_hormone_trends(ax5, engine)
        self._plot_stress_timeline(ax6, engine)
        self._plot_regulation_effectiveness(ax7, engine)
        self._plot_uncertainty_evolution(ax8, engine)
        self._plot_confidence_distribution(ax9, engine)
        self._plot_mood_dynamics(ax10, engine)
        self._plot_benchmark_comparison(ax11, episodes, engine)
        self._plot_performance_metrics(ax12, engine)
        self._plot_correlation_matrix(ax13, episodes, engine)
        self._plot_opponent_process(ax14, episodes)
        self._plot_summary_statistics(ax15, episodes, engine)

        plt.suptitle('COMPREHENSIVE EMOTION ANALYTICS DASHBOARD\nAll Metrics, Trends, Benchmarks & Comparisons', 
                     fontsize=18, fontweight='bold', y=0.995)

        # Save with high quality
        plt.savefig('comprehensive_analytics.png', dpi=300, bbox_inches='tight')
        print("[INFO] Saved: comprehensive_analytics.png")

        # Generate separate detailed reports
        self._generate_statistical_report(episodes, engine)
        self._generate_trend_analysis(episodes, engine)
        self._generate_benchmark_report(episodes, engine)

        plt.show(block=False)
        plt.pause(0.1)

    def _plot_temporal_trends(self, ax, episodes, engine):
        """1. Temporal Trends with Moving Averages"""
        ax.set_title('TEMPORAL EMOTION TRENDS', fontsize=12, fontweight='bold')

        # Timeline
        times = [e['start_time'] for e in episodes]
        emotions = [e['emotion'] for e in episodes]
        intensities = [e['peak_intensity'] for e in episodes]

        # Scatter plot
        for emo in set(emotions):
            mask = [e == emo for e in emotions]
            t = [times[i] for i in range(len(times)) if mask[i]]
            inten = [intensities[i] for i in range(len(intensities)) if mask[i]]
            ax.scatter(t, inten, c=self.emotion_colors[emo], s=100, 
                      label=emo.upper(), alpha=0.7, edgecolors='black', linewidth=1)

        # Moving average
        if len(times) >= 3:
            # Sort by time
            sorted_idx = np.argsort(times)
            sorted_times = [times[i] for i in sorted_idx]
            sorted_intensities = [intensities[i] for i in sorted_idx]

            # Apply Savitzky-Golay filter for smooth trend
            if len(sorted_intensities) >= 5:
                smooth = savgol_filter(sorted_intensities, 
                                      min(5, len(sorted_intensities) if len(sorted_intensities) % 2 == 1 else len(sorted_intensities)-1), 
                                      2)
                ax.plot(sorted_times, smooth, 'k--', linewidth=2, alpha=0.5, label='Trend')

        ax.set_xlabel('Time (seconds)', fontweight='bold')
        ax.set_ylabel('Intensity', fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_emotion_distribution(self, ax, episodes):
        """2. Emotion Distribution Pie Chart"""
        ax.set_title('EMOTION DISTRIBUTION', fontsize=12, fontweight='bold')

        emotions = [e['emotion'] for e in episodes]
        counts = Counter(emotions)

        colors = [self.emotion_colors[emo] for emo in counts.keys()]
        explode = [0.05] * len(counts)

        wedges, texts, autotexts = ax.pie(counts.values(), labels=[e.upper() for e in counts.keys()],
                                           autopct='%1.1f%%', colors=colors, explode=explode,
                                           startangle=90, textprops={'fontweight': 'bold', 'fontsize': 9})

        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(10)

    def _plot_duration_statistics(self, ax, episodes):
        """3. Duration Statistics Box Plot"""
        ax.set_title('DURATION STATISTICS', fontsize=12, fontweight='bold')

        # Group durations by emotion
        emotion_durations = defaultdict(list)
        for ep in episodes:
            emotion_durations[ep['emotion']].append(ep['duration'])

        # Box plot
        data = []
        labels = []
        colors = []
        for emo, durs in emotion_durations.items():
            data.append(durs)
            labels.append(emo.upper())
            colors.append(self.emotion_colors[emo])

        bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)

        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel('Duration (seconds)', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    def _plot_vad_dynamics(self, ax, episodes, engine):
        """4. VAD Dimensions Over Time"""
        ax.set_title('VAD DYNAMICS OVER TIME', fontsize=12, fontweight='bold')

        times = [e['start_time'] for e in episodes]
        valences = [VAD_MAPPING[e['emotion']]['valence'] for e in episodes]
        arousals = [VAD_MAPPING[e['emotion']]['arousal'] for e in episodes]
        dominances = [VAD_MAPPING[e['emotion']]['dominance'] for e in episodes]

        ax.plot(times, valences, 'o-', label='Valence', color='#FF6B6B', linewidth=2, markersize=8)
        ax.plot(times, arousals, 's-', label='Arousal', color='#4ECDC4', linewidth=2, markersize=8)
        ax.plot(times, dominances, '^-', label='Dominance', color='#95E1D3', linewidth=2, markersize=8)

        # Add reference line at 0.5 (neutral)
        ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, label='Neutral')

        ax.set_xlabel('Time (seconds)', fontweight='bold')
        ax.set_ylabel('VAD Value', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    def _plot_hormone_trends(self, ax, engine):
        """5. Hormone Trends"""
        ax.set_title('HORMONE LEVELS', fontsize=12, fontweight='bold')

        hormones = ['Cortisol', 'Dopamine', 'Serotonin']
        values = [engine.cortisol, engine.dopamine, engine.serotonin]
        colors = ['#DC143C', '#FFD700', '#4682B4']

        bars = ax.barh(hormones, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

        # Add values
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(val + 0.02, i, f'{val:.3f}', va='center', fontweight='bold')

        # Add reference lines
        ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='Normal')
        ax.axvline(0.7, color='orange', linestyle='--', alpha=0.5, label='Elevated')

        ax.set_xlabel('Level', fontweight='bold')
        ax.set_xlim(0, 1.1)
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='x')

    def _plot_stress_timeline(self, ax, engine):
        """6. Stress Index Timeline"""
        ax.set_title('STRESS INDEX', fontsize=12, fontweight='bold')

        # Stress gauge
        stress = engine.stress_index

        # Color based on stress level
        if stress < 0.4:
            color = '#4CAF50'  # Green
            status = 'LOW'
        elif stress < 0.6:
            color = '#FFC107'  # Yellow
            status = 'MODERATE'
        elif stress < 0.8:
            color = '#FF9800'  # Orange
            status = 'HIGH'
        else:
            color = '#F44336'  # Red
            status = 'SEVERE'

        # Horizontal bar gauge
        ax.barh([0], [stress], color=color, alpha=0.8, height=0.5, edgecolor='black', linewidth=2)
        ax.barh([0], [1-stress], left=[stress], color='lightgray', alpha=0.3, height=0.5)

        # Add text
        ax.text(stress/2, 0, f'{stress:.2f}', ha='center', va='center', 
               fontsize=14, fontweight='bold', color='white')
        ax.text(0.5, -0.4, f'STATUS: {status}', ha='center', fontsize=11, fontweight='bold')

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 0.6)
        ax.axis('off')

    def _plot_regulation_effectiveness(self, ax, engine):
        """7. Regulation Effectiveness"""
        ax.set_title('EMOTION REGULATION ANALYSIS', fontsize=12, fontweight='bold')

        strategies = ['Reappraisal', 'Suppression', 'Acceptance']
        effectiveness = [0.90, 0.50, 0.75]
        effort = [0.60, 0.70, 0.30]

        x = np.arange(len(strategies))
        width = 0.35

        bars1 = ax.bar(x - width/2, effectiveness, width, label='Effectiveness', 
                      color='#4CAF50', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, effort, width, label='Effort Required',
                      color='#FF9800', alpha=0.8, edgecolor='black')

        ax.set_ylabel('Score', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=15, ha='right')
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')

        # Highlight current strategy
        if engine.regulation_active:
            idx = ['reappraisal', 'suppression', 'acceptance'].index(engine.regulation_strategy)
            ax.axvline(idx, color='red', linestyle='--', linewidth=2, alpha=0.5)

    def _plot_uncertainty_evolution(self, ax, engine):
        """8. Uncertainty Evolution"""
        ax.set_title('UNCERTAINTY COMPONENTS', fontsize=12, fontweight='bold')

        labels = ['Total', 'Aleatoric\n(Data)', 'Epistemic\n(Model)']
        values = [engine.ekf.total_uncertainty, 
                 engine.ekf.aleatoric_uncertainty,
                 engine.ekf.epistemic_uncertainty]
        colors = ['#9C27B0', '#2196F3', '#FF5722']

        bars = ax.bar(labels, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

        # Add values on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

        ax.set_ylabel('Uncertainty', fontweight='bold')
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(True, alpha=0.3, axis='y')

    def _plot_confidence_distribution(self, ax, engine):
        """9. Confidence Distribution"""
        ax.set_title('PREDICTION CONFIDENCE', fontsize=12, fontweight='bold')

        confidence = engine.ekf.prediction_confidence

        # Radial gauge
        theta = np.linspace(0, np.pi, 100)
        r = np.ones_like(theta)

        ax = plt.subplot(5, 4, 9, projection='polar')
        ax.plot(theta, r, 'k-', linewidth=3)
        ax.fill_between(theta, 0, r, alpha=0.1, color='gray')

        # Fill confidence
        conf_theta = theta[:int(confidence * len(theta))]
        conf_r = r[:len(conf_theta)]

        if confidence > 0.75:
            color = '#4CAF50'
        elif confidence > 0.50:
            color = '#FFC107'
        else:
            color = '#F44336'

        ax.fill_between(conf_theta, 0, conf_r, alpha=0.8, color=color)

        # Add text
        ax.text(np.pi/2, 0.5, f'{confidence:.2f}', ha='center', va='center',
               fontsize=16, fontweight='bold')

        ax.set_ylim(0, 1)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.set_title('PREDICTION CONFIDENCE', fontsize=10, fontweight='bold', pad=20)

    def _plot_mood_dynamics(self, ax, engine):
        """10. Mood Dynamics"""
        ax.set_title('MOOD DYNAMICS (State vs Trait)', fontsize=12, fontweight='bold')

        categories = ['Current\nMood\n(State)', 'Baseline\nMood\n(Trait)', 'Divergence']
        values = [engine.current_mood, engine.baseline_mood, 
                 abs(engine.current_mood - engine.baseline_mood)]
        colors = ['#FF6B6B', '#4ECDC4', '#FFE66D']

        bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

        # Add inertia annotation
        ax.text(0.5, 0.95, f'Emotional Inertia: {engine.emotional_inertia:.2f}',
               transform=ax.transAxes, ha='center', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_ylabel('Value', fontweight='bold')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')

    def _plot_benchmark_comparison(self, ax, episodes, engine):
        """11. Benchmark Comparison"""
        ax.set_title('PERFORMANCE BENCHMARKS', fontsize=12, fontweight='bold')

        # Compare with theoretical benchmarks
        metrics = ['Avg\nIntensity', 'Avg\nDuration', 'Regulation\nSuccess', 'EKF\nConfidence']

        avg_intensity = np.mean([e['peak_intensity'] for e in episodes])
        avg_duration = np.mean([e['duration'] for e in episodes])

        actual = [avg_intensity, avg_duration/10, engine.regulation_success_rate, engine.ekf.prediction_confidence]
        benchmark = [0.60, 0.30, 0.70, 0.75]  # Theoretical optimal values

        x = np.arange(len(metrics))
        width = 0.35

        bars1 = ax.bar(x - width/2, actual, width, label='Actual', 
                      color='#2196F3', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, benchmark, width, label='Benchmark',
                      color='#4CAF50', alpha=0.8, edgecolor='black')

        ax.set_ylabel('Score', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')

    def _plot_performance_metrics(self, ax, engine):
        """12. System Performance Metrics"""
        ax.set_title('SYSTEM METRICS', fontsize=12, fontweight='bold')
        ax.axis('off')

        metrics = [
            ('Processing Frames', f'{engine.frame_count}'),
            ('Stored Memories', f'{len(engine.emotional_memory)}'),
            ('EKF Uncertainty', f'{engine.ekf.total_uncertainty:.3f}'),
            ('Stress Index', f'{engine.stress_index:.3f}'),
            ('Wellbeing', f'{(engine.dopamine*0.4 + engine.serotonin*0.4 - engine.cortisol*0.2):.3f}'),
            ('Inertia', f'{engine.emotional_inertia:.3f}')
        ]

        y = 0.9
        for label, value in metrics:
            # Label
            ax.text(0.1, y, f'{label}:', fontsize=10, fontweight='bold')
            # Value with colored box
            val_float = float(value.replace('s', '')) if 's' in value else float(value)
            if val_float < 0.4:
                color = '#4CAF50'
            elif val_float < 0.7:
                color = '#FFC107'
            else:
                color = '#FF5722'

            ax.text(0.7, y, value, fontsize=10, ha='right',
                   bbox=dict(boxstyle='round', facecolor=color, alpha=0.5))
            y -= 0.15

    def _plot_correlation_matrix(self, ax, episodes, engine):
        """13. Correlation Heatmap"""
        ax.set_title('CORRELATION MATRIX', fontsize=12, fontweight='bold')

        # Create correlation matrix
        valences = [VAD_MAPPING[e['emotion']]['valence'] for e in episodes]
        arousals = [VAD_MAPPING[e['emotion']]['arousal'] for e in episodes]
        intensities = [e['peak_intensity'] for e in episodes]
        durations = [e['duration'] for e in episodes]

        data = np.array([valences, arousals, intensities, durations])
        corr = np.corrcoef(data)

        labels = ['Valence', 'Arousal', 'Intensity', 'Duration']

        im = ax.imshow(corr, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)

        # Add correlation values
        for i in range(len(labels)):
            for j in range(len(labels)):
                text = ax.text(j, i, f'{corr[i, j]:.2f}',
                             ha="center", va="center", color="black", fontweight='bold')

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def _plot_opponent_process(self, ax, episodes):
        """14. Opponent Process Analysis"""
        ax.set_title('OPPONENT PROCESS', fontsize=12, fontweight='bold')

        # Show opponent pairs
        emotions = [e['emotion'] for e in episodes]
        opponent_pairs = []
        for emo in set(emotions):
            opp = OPPONENT_EMOTIONS.get(emo, 'neutral')
            opponent_pairs.append((emo, opp))

        y_pos = 0
        for emotion, opponent in opponent_pairs:
            # Draw emotion bar
            ax.barh(y_pos, 0.4, height=0.3, left=0, 
                   color=self.emotion_colors[emotion], alpha=0.8, edgecolor='black')
            ax.text(0.2, y_pos, emotion.upper(), ha='center', va='center', 
                   fontsize=9, fontweight='bold')

            # Draw arrow
            ax.arrow(0.45, y_pos, 0.1, 0, head_width=0.1, head_length=0.05, 
                    fc='black', ec='black')

            # Draw opponent bar
            ax.barh(y_pos, 0.4, height=0.3, left=0.6,
                   color=self.emotion_colors[opponent], alpha=0.8, edgecolor='black')
            ax.text(0.8, y_pos, opponent.upper(), ha='center', va='center',
                   fontsize=9, fontweight='bold')

            y_pos += 0.5

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.3, y_pos)
        ax.axis('off')

    def _plot_summary_statistics(self, ax, episodes, engine):
        """15. Summary Statistics"""
        ax.set_title('SUMMARY STATISTICS', fontsize=12, fontweight='bold')
        ax.axis('off')

        # Calculate statistics
        total = len(episodes)
        avg_intensity = np.mean([e['peak_intensity'] for e in episodes])
        avg_duration = np.mean([e['duration'] for e in episodes])
        std_duration = np.std([e['duration'] for e in episodes])

        summary = f"""
EPISODES: {total}

INTENSITY:
• Mean: {avg_intensity:.3f}
• Max: {max([e['peak_intensity'] for e in episodes]):.3f}
• Min: {min([e['peak_intensity'] for e in episodes]):.3f}

DURATION:
• Mean: {avg_duration:.2f}s
• Std Dev: {std_duration:.2f}s
• Total: {sum([e['duration'] for e in episodes]):.2f}s

SYSTEM STATE:
• Confidence: {engine.ekf.prediction_confidence:.3f}
• Uncertainty: {engine.ekf.total_uncertainty:.3f}
• Stress: {engine.stress_index:.3f}
• Wellbeing: {(engine.dopamine*0.4 + engine.serotonin*0.4):.3f}
"""

        ax.text(0.1, 0.9, summary, fontsize=9, verticalalignment='top',
               family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    def _generate_statistical_report(self, episodes, engine):
        """Generate detailed statistical report"""
        report = f"""
{'='*80}
STATISTICAL ANALYSIS REPORT
{'='*80}

1. DESCRIPTIVE STATISTICS:
   {'─'*60}
   Total Episodes: {len(episodes)}
   Mean Intensity: {np.mean([e['peak_intensity'] for e in episodes]):.4f}
   Std Dev Intensity: {np.std([e['peak_intensity'] for e in episodes]):.4f}
   Mean Duration: {np.mean([e['duration'] for e in episodes]):.4f}s
   Std Dev Duration: {np.std([e['duration'] for e in episodes]):.4f}s

2. EMOTION DISTRIBUTION:
   {'─'*60}
"""
        counts = Counter([e['emotion'] for e in episodes])
        for emo, count in counts.most_common():
            pct = (count / len(episodes)) * 100
            report += f"   {emo.upper():12s}: {count:3d} ({pct:5.1f}%)\n"

        report += f"""
3. VAD ANALYSIS:
   {'─'*60}
   Mean Valence: {np.mean([VAD_MAPPING[e['emotion']]['valence'] for e in episodes]):.4f}
   Mean Arousal: {np.mean([VAD_MAPPING[e['emotion']]['arousal'] for e in episodes]):.4f}
   Mean Dominance: {np.mean([VAD_MAPPING[e['emotion']]['dominance'] for e in episodes]):.4f}

4. SYSTEM PERFORMANCE:
   {'─'*60}
   EKF Confidence: {engine.ekf.prediction_confidence:.4f}
   Total Uncertainty: {engine.ekf.total_uncertainty:.4f}
   Aleatoric Uncertainty: {engine.ekf.aleatoric_uncertainty:.4f}
   Epistemic Uncertainty: {engine.ekf.epistemic_uncertainty:.4f}

5. BIOPSYCHOLOGICAL STATE:
   {'─'*60}
   Cortisol: {engine.cortisol:.4f}
   Dopamine: {engine.dopamine:.4f}
   Serotonin: {engine.serotonin:.4f}
   Stress Index: {engine.stress_index:.4f}
   Heart Rate: {engine.heart_rate:.4f}
   Muscle Tension: {engine.muscle_tension:.4f}

6. MOOD DYNAMICS:
   {'─'*60}
   Current Mood: {engine.current_mood:.4f}
   Baseline Mood: {engine.baseline_mood:.4f}
   Emotional Inertia: {engine.emotional_inertia:.4f}
   State-Trait Divergence: {abs(engine.current_mood - engine.baseline_mood):.4f}

7. REGULATION:
   {'─'*60}
   Active: {engine.regulation_active}
   Strategy: {engine.regulation_strategy}
   Success Rate: {engine.regulation_success_rate:.4f}

{'='*80}
"""

        with open('statistical_report.txt', 'w') as f:
            f.write(report)

        print("[INFO] Saved: statistical_report.txt")

    def _generate_trend_analysis(self, episodes, engine):
        """Generate trend analysis report"""
        # Save trends data
        trends_data = {
            'timestamps': [e['start_time'] for e in episodes],
            'emotions': [e['emotion'] for e in episodes],
            'intensities': [e['peak_intensity'] for e in episodes],
            'durations': [e['duration'] for e in episodes],
            'valences': [VAD_MAPPING[e['emotion']]['valence'] for e in episodes],
            'arousals': [VAD_MAPPING[e['emotion']]['arousal'] for e in episodes]
        }

        df_trends = pd.DataFrame(trends_data)
        df_trends.to_csv('trend_analysis.csv', index=False)
        print("[INFO] Saved: trend_analysis.csv")

    def _generate_benchmark_report(self, episodes, engine):
        """Generate benchmark comparison report"""
        benchmark_data = {
            'Metric': ['Average Intensity', 'Average Duration', 'Regulation Success', 
                      'EKF Confidence', 'Stress Index', 'Wellbeing'],
            'Actual': [
                np.mean([e['peak_intensity'] for e in episodes]),
                np.mean([e['duration'] for e in episodes]),
                engine.regulation_success_rate,
                engine.ekf.prediction_confidence,
                engine.stress_index,
                engine.dopamine*0.4 + engine.serotonin*0.4 - engine.cortisol*0.2
            ],
            'Benchmark': [0.60, 3.0, 0.70, 0.75, 0.40, 0.65],
            'Status': []
        }

        for actual, benchmark in zip(benchmark_data['Actual'], benchmark_data['Benchmark']):
            if actual >= benchmark * 0.9:
                benchmark_data['Status'].append('EXCELLENT')
            elif actual >= benchmark * 0.7:
                benchmark_data['Status'].append('GOOD')
            else:
                benchmark_data['Status'].append('NEEDS IMPROVEMENT')

        df_bench = pd.DataFrame(benchmark_data)
        df_bench.to_csv('benchmark_comparison.csv', index=False)
        print("[INFO] Saved: benchmark_comparison.csv")


def get_video_source():
    """
    Prompt user to select video source: webcam or URL
    Returns the appropriate video source for cv2.VideoCapture
    """
    print("\n" + "="*80)
    print("EMOTION DETECTION SYSTEM - VIDEO SOURCE SELECTION")
    print("="*80)
    print("\nSelect your video input source:\n")
    print("  [1] Webcam (default camera)")
    print("  [2] Video URL (HTTP/HTTPS stream or local file path)")
    print("  [3] Webcam (specific device ID)")
    print("\n" + "-"*80)
    
    while True:
        try:
            choice = input("\nEnter your choice (1/2/3): ").strip()
            
            if choice == '1':
                print("[SELECTED] Using default webcam (device 0)")
                return 0
            
            elif choice == '2':
                url = input("\nEnter video URL or file path: ").strip()
                if url:
                    print(f"[SELECTED] Using video URL: {url}")
                    return url
                else:
                    print("[ERROR] URL cannot be empty. Please try again.")
            
            elif choice == '3':
                device_id = input("\nEnter webcam device ID (e.g., 0, 1, 2): ").strip()
                try:
                    device_id = int(device_id)
                    print(f"[SELECTED] Using webcam device {device_id}")
                    return device_id
                except ValueError:
                    print("[ERROR] Invalid device ID. Please enter a number.")
            
            else:
                print("[ERROR] Invalid choice. Please enter 1, 2, or 3.")
        
        except KeyboardInterrupt:
            print("\n\n[INFO] Program interrupted by user. Exiting...")
            exit(0)
        except Exception as e:
            print(f"[ERROR] {e}. Please try again.")


if __name__ == "__main__":
    # Get video source from user
    video_source = get_video_source()
    
    # Initialize and run the system
    system = VerboseUnifiedSystem()
    system.run_detection(source=video_source)
