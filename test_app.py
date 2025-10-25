import streamlit as st

st.title("🎉 Sentiment Analyzer Test")
st.write("If you can see this, Streamlit is working!")

st.header("Quick Test")
text = st.text_input("Enter some text:", "Hello World!")
st.write(f"You entered: {text}")

if st.button("Test Button"):
    st.success("Button clicked! Everything is working!")
