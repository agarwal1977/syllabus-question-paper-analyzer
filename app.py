import io, re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Syllabus Coverage Analyzer", page_icon="📚", layout="wide")
st.title("📚 AI Syllabus–Question Paper Coverage Analyzer")
st.caption("Upload syllabus and question paper documents to estimate topic coverage and question alignment.")

def extract(f):
    b=f.getvalue(); n=f.name.lower()
    if n.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(b)).pages)
    if n.endswith(".docx"):
        from docx import Document
        d=Document(io.BytesIO(b))
        return "\n".join([p.text for p in d.paragraphs]+[" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows])
    return b.decode("utf-8",errors="replace")

def clean(s):
    return re.sub(r"\n{3,}","\n\n",re.sub(r"[ \t]+"," ",s)).strip()

def syllabus_topics(text):
    lines=[re.sub(r"\s+"," ",x).strip(" •-\t") for x in text.splitlines() if x.strip()]
    head=re.compile(r"^(unit|module|chapter|section)\s*[\wivx.-]*",re.I)
    sections=[]; title="General syllabus"; body=[]
    for line in lines:
        if head.match(line) and body:
            sections.append((title," ".join(body))); title=line; body=[]
        elif head.match(line): title=line
        else: body.append(line)
    if body: sections.append((title," ".join(body)))
    if not sections: sections=[("Syllabus"," ".join(lines))]
    out=[]
    for unit,txt in sections:
        parts=[x.strip() for x in re.split(r"(?<=[.;])\s+|;\s*|•",txt) if len(x.strip())>=15]
        if len(parts)<=1 and len(txt)>450:
            w=txt.split(); parts=[" ".join(w[i:i+75]) for i in range(0,len(w),75)]
        if not parts and txt: parts=[txt]
        out += [{"unit":unit,"topic":p} for p in parts]
    return out

def questions_from(text):
    lines=[re.sub(r"\s+"," ",x).strip() for x in text.splitlines() if x.strip()]
    start=re.compile(r"^(?:(?:Q(?:uestion)?\s*)?\d{1,2}\s*[\.\):]|[a-z]\s*[\)\.]|\([a-z0-9ivx]+\))\s*",re.I)
    blocks=[]; cur=[]
    for line in lines:
        if start.match(line) and cur: blocks.append(" ".join(cur)); cur=[line]
        else: cur.append(line)
    if cur: blocks.append(" ".join(cur))
    blocks=[x for x in blocks if len(x.split())>=4]
    if len(blocks)<=1:
        blocks=[x.strip().replace("\n"," ") for x in re.split(r"\n\s*\n",text) if len(x.split())>=5]
    return blocks

def marks(q):
    m=re.search(r"(?:\[(\d{1,3})\s*marks?\]|\((\d{1,3})\s*marks?\)|(\d{1,3})\s*marks?\b)",q,re.I)
    return float(next(x for x in m.groups() if x)) if m else np.nan

def match(qs,ts,semantic):
    if semantic:
        try:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
            model=SentenceTransformer("all-MiniLM-L6-v2")
            return cosine_similarity(model.encode(qs,normalize_embeddings=True),model.encode(ts,normalize_embeddings=True)), "Sentence-Transformer semantic embeddings"
        except Exception as e:
            st.warning(f"Semantic model unavailable; falling back to TF-IDF: {e}")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    v=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
    x=v.fit_transform(ts+qs)
    return cosine_similarity(x[len(ts):],x[:len(ts)]), "TF-IDF lexical similarity"

with st.sidebar:
    st.header("Settings")
    semantic=st.selectbox("Matching engine",["Semantic embeddings (recommended)","TF-IDF (faster)"]).startswith("Semantic")
    threshold=st.slider("Match threshold",0.05,0.80,0.25,0.05)
l,r=st.columns(2)
with l:
    st.subheader("1. Syllabus")
    sf=st.file_uploader("Upload syllabus",type=["pdf","docx","txt","md"])
with r:
    st.subheader("2. Question paper")
    qf=st.file_uploader("Upload question paper",type=["pdf","docx","txt","md"])

if sf and qf:
    try: stxt=clean(extract(sf)); qtxt=clean(extract(qf))
    except Exception as e: st.error(f"Could not extract document text: {e}"); st.stop()
    if len(stxt)<60 or len(qtxt)<25:
        st.error("Insufficient text extracted. Scanned PDFs need OCR before upload."); st.stop()
    topics=syllabus_topics(stxt); qs=questions_from(qtxt)
    if not topics or not qs: st.error("Could not identify topics/questions. Try text-based documents or clean TXT files."); st.stop()
    st.info(f"Extracted {len(topics)} syllabus topic segments and {len(qs)} question blocks.")
    with st.spinner("Comparing questions with syllabus topics..."): sim,engine=match(qs,[x["topic"] for x in topics],semantic)
    bestq=sim.max(axis=1); bestt=sim.max(axis=0); covered=bestt>=threshold
    coverage=100*covered.mean(); qalign=100*(bestq>=threshold).mean()
    rows=[]
    for i,q in enumerate(qs):
        j=int(np.argmax(sim[i])); rows.append({"Question":f"Q{i+1}","Question text":q,"Detected marks":marks(q),"Best matching unit":topics[j]["unit"],"Matched syllabus topic":topics[j]["topic"],"Similarity":float(sim[i,j]),"Status":"Matched" if sim[i,j]>=threshold else "Review / weak match"})
    result=pd.DataFrame(rows)
    units=[]
    for u in dict.fromkeys(t["unit"] for t in topics):
        ix=[i for i,t in enumerate(topics) if t["unit"]==u]
        units.append({"Unit / section":u,"Topic segments":len(ix),"Covered segments":int(covered[ix].sum()),"Estimated coverage (%)":round(100*covered[ix].mean(),1)})
    udf=pd.DataFrame(units)
    st.subheader("3. Coverage summary")
    a,b,c,d=st.columns(4)
    a.metric("Syllabus segments",len(topics)); b.metric("Question blocks",len(qs)); c.metric("Estimated syllabus coverage",f"{coverage:.1f}%"); d.metric("Questions aligned",f"{qalign:.1f}%")
    st.caption(f"Engine: {engine}. Coverage = share of extracted syllabus segments with at least one question match above threshold.")
    x,y=st.columns(2)
    with x: st.markdown("**Unit-wise coverage**"); st.dataframe(udf,use_container_width=True,hide_index=True)
    with y: st.plotly_chart(px.bar(udf,x="Unit / section",y="Estimated coverage (%)",range_y=[0,100]),use_container_width=True)
    st.subheader("4. Question-to-syllabus mapping")
    st.dataframe(result.drop(columns=["Question text","Matched syllabus topic"]),use_container_width=True,hide_index=True,
        column_config={"Similarity":st.column_config.ProgressColumn("Similarity",min_value=0,max_value=1,format="%.2f")})
    with st.expander("Show full question text and matched topic"):
        for _,z in result.iterrows():
            st.markdown(f"**{z['Question']} — {z['Status']} ({z['Similarity']:.2f})**")
            st.write("Question:",z["Question text"]); st.write("Matched topic:",z["Matched syllabus topic"])
    missing=[{"Unit":t["unit"],"Uncovered syllabus topic":t["topic"],"Best similarity":round(float(bestt[i]),3)} for i,t in enumerate(topics) if not covered[i]]
    st.subheader("5. Uncovered or weakly covered topics")
    if missing: st.warning(f"{len(missing)} topic segments have no match above threshold."); st.dataframe(pd.DataFrame(missing),use_container_width=True,hide_index=True)
    else: st.success("All extracted syllabus segments have a match above the selected threshold.")
    valid=result.dropna(subset=["Detected marks"])
    if not valid.empty and valid["Detected marks"].sum()>0:
        pct=100*valid.loc[valid.Similarity>=threshold,"Detected marks"].sum()/valid["Detected marks"].sum()
        st.metric("Marks-weighted question alignment",f"{pct:.1f}%")
    else: st.info("For marks-weighted alignment, write marks as [10 marks] or (10 marks) in the question text.")
    st.download_button("Download question mapping CSV",result.to_csv(index=False).encode("utf-8"),"syllabus_question_mapping.csv","text/csv")
    st.download_button("Download unit coverage CSV",udf.to_csv(index=False).encode("utf-8"),"syllabus_unit_coverage.csv","text/csv")
else:
    st.info("Upload both documents to start. Supported: searchable PDF, DOCX, TXT and MD.")
    st.markdown("Scanned/image-only PDFs require OCR first. Faculty review is essential: text similarity is an estimate, not a definitive academic judgement.")
st.divider()
st.caption("Academic decision-support prototype. Review question segmentation, topic matches and coverage scores before using the report.")
