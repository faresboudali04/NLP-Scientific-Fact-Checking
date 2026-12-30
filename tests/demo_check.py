"""Integration check after training. Run from repository root."""
from streamlit.testing.v1 import AppTest
from src.core import read
app = AppTest.from_file('app/demo.py',default_timeout=180).run()
for text in ['', 'zzzxyzabc', 'Exercise changes blood pressure.',read('claims_dev')[0]['claim']]:
    app.text_area[0].set_value(text)
    app.checkbox[0].set_value(text.startswith('Exercise'))
    app.button[0].click().run()
    assert not app.exception,app.exception
    if not text:
        assert app.error
    elif text.startswith('zzz'):
        assert 'abstained' in app.info[0].value
    else:
        assert len(app.subheader)==(2 if text.startswith('Exercise') else 1)
        assert app.info
    print(text,[s.value for s in app.subheader])
