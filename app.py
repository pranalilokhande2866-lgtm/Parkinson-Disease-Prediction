import pickle
import streamlit as st
import numpy as np

# Load the saved SVM model
with open("deploy_SVM.pkl", "rb") as file:
    model = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="Parkinson's Disease Prediction",
    page_icon="🧠",
    layout="wide"
)

# App title
st.title("🧠 Parkinson's Disease Prediction")

st.write(
    "This application uses a machine learning model to predict "
    "Parkinson's disease status based on voice measurements."
)

st.warning(
    "This is an educational ML project, not a medical diagnostic tool."
)

st.info(
    "The values required below are numerical measurements extracted "
    "from a voice recording using voice-analysis software. "
    "Do not guess or enter random values."
)

st.subheader("Enter Voice Measurement Values")

st.write(
    "Enter all 22 voice measurement values below. "
    "All fields are required for prediction."
)

# Input fields
col1, col2 = st.columns(2)

with col1:

    st.markdown("### Voice Pitch")

    fo = st.number_input(
        "Average Voice Pitch (Hz)",
        value=None,
        format="%.6f",
        placeholder="Enter average voice pitch",
        help="The average pitch of the voice."
    )

    fhi = st.number_input(
        "Highest Voice Pitch (Hz)",
        value=None,
        format="%.6f",
        placeholder="Enter highest voice pitch",
        help="The highest pitch detected in the voice recording."
    )

    flo = st.number_input(
        "Lowest Voice Pitch (Hz)",
        value=None,
        format="%.6f",
        placeholder="Enter lowest voice pitch",
        help="The lowest pitch detected in the voice recording."
    )

    st.markdown("### Pitch Variation (Jitter)")

    jitter_percent = st.number_input(
        "Pitch Variation (%)",
        value=None,
        format="%.6f",
        placeholder="Enter pitch variation",
        help=(
            "How much the voice pitch changes between repeated "
            "voice vibrations, expressed as a percentage."
        )
    )

    jitter_abs = st.number_input(
        "Absolute Pitch Variation",
        value=None,
        format="%.8f",
        placeholder="Enter absolute pitch variation",
        help=(
            "The average absolute change in the timing of "
            "successive voice vibrations."
        )
    )

    rap = st.number_input(
        "Short-Term Pitch Variation (RAP)",
        value=None,
        format="%.6f",
        placeholder="Enter RAP value",
        help=(
            "Measures how much the pitch varies across a few "
            "nearby voice vibrations."
        )
    )

    ppq = st.number_input(
        "Pitch Variation Quotient (PPQ)",
        value=None,
        format="%.6f",
        placeholder="Enter PPQ value",
        help=(
            "Measures how consistently the voice repeats "
            "its pitch over a short period."
        )
    )

    ddp = st.number_input(
        "Difference in Pitch Variation (DDP)",
        value=None,
        format="%.6f",
        placeholder="Enter DDP value",
        help=(
            "A measurement related to short-term changes "
            "in voice pitch."
        )
    )

    st.markdown("### Voice Loudness Variation (Shimmer)")

    shimmer = st.number_input(
        "Loudness Variation",
        value=None,
        format="%.6f",
        placeholder="Enter shimmer value",
        help=(
            "How much the loudness changes between "
            "repeated voice vibrations."
        )
    )

    shimmer_db = st.number_input(
        "Loudness Variation (dB)",
        value=None,
        format="%.6f",
        placeholder="Enter loudness variation in dB",
        help=(
            "The variation in voice loudness measured "
            "in decibels."
        )
    )

    apq3 = st.number_input(
        "Short-Term Loudness Variation (APQ3)",
        value=None,
        format="%.6f",
        placeholder="Enter APQ3 value",
        help=(
            "Measures loudness variation across "
            "3 nearby voice vibrations."
        )
    )


with col2:

    st.markdown("### Voice Loudness Variation (Continued)")

    apq5 = st.number_input(
        "Loudness Variation Over 5 Cycles (APQ5)",
        value=None,
        format="%.6f",
        placeholder="Enter APQ5 value",
        help=(
            "Measures loudness variation across "
            "5 nearby voice vibrations."
        )
    )

    apq = st.number_input(
        "Loudness Variation Quotient (APQ)",
        value=None,
        format="%.6f",
        placeholder="Enter APQ value",
        help=(
            "A measure of how consistently the voice "
            "maintains its loudness."
        )
    )

    dda = st.number_input(
        "Difference in Loudness Variation (DDA)",
        value=None,
        format="%.6f",
        placeholder="Enter DDA value",
        help=(
            "A measurement related to changes in loudness "
            "between voice vibrations."
        )
    )

    st.markdown("### Voice Noise Measurements")

    nhr = st.number_input(
        "Voice Noise Level (NHR)",
        value=None,
        format="%.6f",
        placeholder="Enter NHR value",
        help=(
            "The amount of noise compared with the "
            "harmonic parts of the voice."
        )
    )

    hnr = st.number_input(
        "Voice Clarity Level (HNR)",
        value=None,
        format="%.6f",
        placeholder="Enter HNR value",
        help=(
            "The amount of harmonic sound compared with noise. "
            "A higher value generally indicates a more "
            "harmonic voice signal."
        )
    )

    st.markdown("### Voice Complexity Measurements")

    rpde = st.number_input(
        "Voice Irregularity (RPDE)",
        value=None,
        format="%.6f",
        placeholder="Enter RPDE value",
        help=(
            "Measures the irregularity or complexity "
            "of the voice signal."
        )
    )

    dfa = st.number_input(
        "Voice Pattern Consistency (DFA)",
        value=None,
        format="%.6f",
        placeholder="Enter DFA value",
        help=(
            "Measures patterns in the voice signal "
            "over different time scales."
        )
    )

    spread1 = st.number_input(
        "Pitch Spread Measure 1 (spread1)",
        value=None,
        format="%.6f",
        placeholder="Enter spread1 value",
        help=(
            "A mathematical measurement describing "
            "variation in voice pitch."
        )
    )

    spread2 = st.number_input(
        "Pitch Spread Measure 2 (spread2)",
        value=None,
        format="%.6f",
        placeholder="Enter spread2 value",
        help=(
            "Another mathematical measurement describing "
            "variation in voice pitch."
        )
    )

    d2 = st.number_input(
        "Voice Complexity (D2)",
        value=None,
        format="%.6f",
        placeholder="Enter D2 value",
        help=(
            "Measures the complexity of patterns "
            "within the voice signal."
        )
    )

    ppe = st.number_input(
        "Pitch Pattern Irregularity (PPE)",
        value=None,
        format="%.6f",
        placeholder="Enter PPE value",
        help=(
            "Measures how irregular the pitch periods "
            "are in the voice recording."
        )
    )


# Collect all user-entered values in the original feature order
input_values = [
    fo, fhi, flo,
    jitter_percent, jitter_abs, rap, ppq, ddp,
    shimmer, shimmer_db, apq3, apq5, apq, dda,
    nhr, hnr, rpde, dfa, spread1, spread2, d2, ppe
]

# Names of the required features
feature_names = [
    "Average Voice Pitch",
    "Highest Voice Pitch",
    "Lowest Voice Pitch",
    "Pitch Variation (%)",
    "Absolute Pitch Variation",
    "RAP",
    "PPQ",
    "DDP",
    "Loudness Variation",
    "Loudness Variation (dB)",
    "APQ3",
    "APQ5",
    "APQ",
    "DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE"
]

# Prediction button
if st.button("Predict Parkinson's Status", type="primary"):

    # Identify missing input fields
    missing_fields = [
        feature_names[i]
        for i, value in enumerate(input_values)
        if value is None
    ]

    # Check whether all required fields are filled
    if missing_fields:

        st.error(
            "Please enter all 22 voice measurement values "
            "before making a prediction."
        )

        st.warning(
            f"Missing fields: {', '.join(missing_fields)}"
        )

    else:

        # Convert user inputs into a NumPy array
        input_data = np.array([input_values], dtype=float)

        # Validate numerical values
        if not np.isfinite(input_data).all():

            st.error("All input values must be finite numbers.")

        else:

            try:
                # Make prediction using the trained SVM model
                prediction = model.predict(input_data)

                st.subheader("Prediction Result")

                if prediction[0] == 1:

                    st.error(
                        "### Prediction: Parkinson's Disease Pattern"
                    )

                    st.write(
                        "The model classified the entered voice "
                        "measurements as **Class 1**, which represents "
                        "Parkinson's disease in the dataset."
                    )

                else:

                    st.success(
                        "### Prediction: No Parkinson's Disease Pattern"
                    )

                    st.write(
                        "The model classified the entered voice "
                        "measurements as **Class 0**, which represents "
                        "the healthy class in the dataset."
                    )

                st.caption(
                    "This is a machine learning prediction for "
                    "educational purposes only. "
                    "It is not a medical diagnosis."
                )

            except ValueError as e:

                st.error(
                    "The model could not process the entered values. "
                    "Check the input features and model preprocessing."
                )

                st.write(str(e))