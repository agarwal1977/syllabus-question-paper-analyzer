
import io, json, re, os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="AI Syllabus & Question Paper Analyzer", page_icon="📚", layout="wide")
st.title("📚 AI Syllabus & Question Paper Analyzer")
st.caption("AI rephrasing, marks allocation and syllabus coverage analysis")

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

def fallback_syllabus(s):
    lines=[x.strip() for x in s.splitlines() if x.strip()]
    pat=re.compile(r"^(unit|module|chapter|section)\s*[\wivx.-]*",re.I)
    units=[]; title="General syllabus"; body=[]
    for line in lines:
        if pat.match(line) and body: units.append((title," ".join(body))); title=line; body=[]
        elif pat.match(line): title=line
        else: body.append(line)
    if body: units.append((title," ".join(body)))
    if not units: units=[("Syllabus"," ".join(lines))]
    out=[]
    for u,txt in units:
        parts=[x.strip() for x in re.split(r"(?<=[.;])\s+|;\s*|•",txt) if len(x.strip())>12]
        if len(parts)<=1 and len(txt)>500:
            w=txt.split(); parts=[" ".join(w[i:i+75]) for i in range(0,len(w),75)]
        out += [{"Unit":u,"Topic (rephrased)":p} for p in (parts or [txt])]
    return pd.DataFrame(out)

def fallback_questions(s):
    lines=[re.sub(r"\s+"," ",x).strip() for x in s.splitlines() if x.strip()]
    pat=re.compile(r"^(?:(?:Q(?:uestion)?\s*)?\d{1,2}\s*[\.\):]|[a-z]\s*[\)\.]|\([a-z0-9ivx]+\))\s*",re.I)
    blocks=[]; cur=[]
    for line in lines:
        if pat.match(line) and cur: blocks.append(" ".join(cur)); cur=[line]
        else: cur.append(line)
    if cur: blocks.append(" ".join(cur))
    blocks=[x for x in blocks if len(x.split())>=4]
    if len(blocks)<=1: blocks=[x.strip().replace("\n"," ") for x in re.split(r"\n\s*\n",s) if len(x.split())>=5]
    rows=[]
    for i,q in enumerate(blocks,1):
        m=re.search(r"(?:\[(\d+)\s*marks?\]|\((\d+)\s*marks?\)|(\d+)\s*marks?\b)",q,re.I)
        mark=float(next(x for x in m.groups() if x)) if m else np.nan
        q=re.sub(r"\s*[\[(]?\d+\s*marks?\s*[\])]?", "", q, flags=re.I).strip()
        rows.append({"Question No.":f"Q{i}","Rephrased question":q,"Marks":mark})
    return pd.DataFrame(rows)

def ai_json(client, model, system, text):
    r=client.chat.completions.create(model=model,temperature=0.2,response_format={"type":"json_object"},
      messages=[{"role":"system","content":system},{"role":"user","content":text[:45000]}])
    return json.loads(r.choices[0].message.content)

def ai_syllabus(client, model, text):
    system=("You are a university curriculum editor. Reorganize the supplied syllabus into units and atomic topic-wise entries. "
    "Rephrase for clarity but preserve every concept, technical term, scope, sequence and academic meaning. Do not add or omit content. "
    "Return JSON only: {\"units\":[{\"unit\":\"Unit title\",\"topics\":[\"topic\"]}]}.")
    data=ai_json(client,model,system,"SYLLABUS:\n"+text)
    rows=[]
    for u in data.get("units",[]):
        for topic in u.get("topics",[]):
            if str(topic).strip(): rows.append({"Unit":str(u.get("unit","Unit")),"Topic (rephrased)":str(topic).strip()})
    if not rows: raise ValueError("No syllabus topics returned by AI.")
    return pd.DataFrame(rows)

def ai_questions(client, model, text):
    system=("You are a university examination editor. Extract every question in order and rephrase into clear academic language. "
    "Preserve original intent, cognitive demand, constraints, data, equations and technical terminology. Do not solve or invent data. "
    "Extract marks if shown; otherwise null. Return JSON only: {\"questions\":[{\"number\":\"Q1\",\"question\":\"...\",\"marks\":5}].")
    data=ai_json(client,model,system,"QUESTION PAPER:\n"+text)
    rows=[]
    for i,q in enumerate(data.get("questions",[]),1):
        if str(q.get("question","")).strip():
            try: mark=float(q["marks"]) if q.get("marks") is not None else np.nan
            except: mark=np.nan
            rows.append({"Question No.":str(q.get("number",f"Q{i}")),"Rephrased question":str(q["question"]).strip(),"Marks":mark})
    if not rows: raise ValueError("No questions returned by AI.")
    return pd.DataFrame(rows)

def similarities(qdf,sdf,semantic):
    qs=qdf["Rephrased question"].astype(str).tolist()
    ts=sdf["Topic (rephrased)"].astype(str).tolist()
    if semantic:
        try:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
            model=SentenceTransformer("all-MiniLM-L6-v2")
            return cosine_similarity(model.encode(qs,normalize_embeddings=True),model.encode(ts,normalize_embeddings=True)),"Semantic embeddings"
        except Exception as e: st.warning(f"Semantic model unavailable; using TF-IDF: {e}")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    v=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
    m=v.fit_transform(ts+qs)
    return cosine_similarity(m[len(ts):],m[:len(ts)]),"TF-IDF"

with st.sidebar:
    st.header("AI configuration")
    key=st.text_input("OpenAI API key (optional)",type="password",help="Used for rephrasing in this session; not stored by the app.")
    model=st.text_input("OpenAI model",value=os.getenv("OPENAI_MODEL","gpt-4.1-mini"))
    semantic=st.selectbox("Matching engine",["Semantic embeddings","TF-IDF (faster)"])=="Semantic embeddings"
    threshold=st.slider("Minimum match threshold",0.05,0.85,0.28,0.05)

c1,c2=st.columns(2)
with c1: sf=st.file_uploader("1. Upload syllabus",type=["pdf","docx","txt","md"])
with c2: qf=st.file_uploader("2. Upload question paper",type=["pdf","docx","txt","md"])

if sf and qf:
    try: raw_s=clean(extract(sf)); raw_q=clean(extract(qf))
    except Exception as e: st.error(f"Document extraction failed: {e}"); st.stop()
    if len(raw_s)<50 or len(raw_q)<25: st.error("Insufficient text extracted. Scanned PDFs require OCR."); st.stop()
    if st.button("✨ Structure and rephrase syllabus and question paper",type="primary",use_container_width=True):
        if not key: st.error("Enter an OpenAI API key in the sidebar, or select the fallback option below.")
        else:
            try:
                from openai import OpenAI
                client=OpenAI(api_key=key)
                with st.spinner("AI is rephrasing and structuring both documents..."):
                    st.session_state.sdf=ai_syllabus(client,model,raw_s)
                    st.session_state.qdf=ai_questions(client,model,raw_q)
                st.success("AI rewriting completed. Review and edit the results before analysis.")
            except Exception as e: st.error(f"AI processing failed: {e}")
    if "sdf" not in st.session_state or "qdf" not in st.session_state:
        st.info("No AI key? Use automatic extraction below. This does not perform AI rephrasing.")
        if st.button("Use automatic extraction (no AI rephrasing)"):
            st.session_state.sdf=fallback_syllabus(raw_s)
            st.session_state.qdf=fallback_questions(raw_q)
    if "sdf" in st.session_state and "qdf" in st.session_state:
        st.subheader("3. Review / edit unit-wise rephrased syllabus")
        sdf=st.data_editor(st.session_state.sdf,num_rows="dynamic",use_container_width=True,key="syllabus_edit")
        st.download_button("Download rephrased syllabus CSV",sdf.to_csv(index=False).encode(),"rephrased_syllabus.csv","text/csv")
        st.subheader("4. Review / edit rephrased questions and assign marks")
        total=st.number_input("Intended total question-paper marks",min_value=1,max_value=1000,value=100)
        qdf=st.data_editor(st.session_state.qdf,num_rows="dynamic",use_container_width=True,key="questions_edit",
          column_config={"Question No.":st.column_config.TextColumn(required=True),
          "Rephrased question":st.column_config.TextColumn(width="large",required=True),
          "Marks":st.column_config.NumberColumn(min_value=0,max_value=1000,step=1,required=True)})
        assigned=pd.to_numeric(qdf["Marks"],errors="coerce").fillna(0).sum()
        st.metric("Marks assigned",f"{assigned:g} / {total}")
        if assigned!=total: st.warning("Marks do not equal the intended total. Edit the Marks column; the app does not invent a marks distribution.")
        st.download_button("Download rephrased question paper with marks",qdf.to_csv(index=False).encode(),"rephrased_question_paper_marks.csv","text/csv")
        if st.button("🔍 Analyse syllabus coverage",use_container_width=True):
            sdf=sdf.dropna(subset=["Topic (rephrased)"]).copy()
            qdf=qdf.dropna(subset=["Rephrased question"]).copy()
            if sdf.empty or qdf.empty: st.error("At least one topic and one question are required.")
            else:
                with st.spinner("Matching questions against syllabus topics..."): sim,engine=similarities(qdf,sdf,semantic)
                bestq=sim.max(axis=1); bestt=sim.max(axis=0); covered=bestt>=threshold
                mapping=[]
                for i,(_,q) in enumerate(qdf.iterrows()):
                    j=int(np.argmax(sim[i]))
                    mapping.append({"Question":q["Question No."],"Rephrased question":q["Rephrased question"],"Marks":q["Marks"],
                    "Matched unit":sdf.iloc[j]["Unit"],"Matched topic":sdf.iloc[j]["Topic (rephrased)"],
                    "Similarity":float(sim[i,j]),"Status":"Matched" if sim[i,j]>=threshold else "Review"})
                mdf=pd.DataFrame(mapping)
                unitrows=[]
                for unit in sdf["Unit"].fillna("Unspecified").unique():
                    ix=np.where(sdf["Unit"].fillna("Unspecified").values==unit)[0]
                    unitrows.append({"Unit":unit,"Topics":len(ix),"Topics covered":int(covered[ix].sum()),"Coverage (%)":round(100*covered[ix].mean(),1)})
                udf=pd.DataFrame(unitrows)
                st.session_state.report={"mapping":mdf,"units":udf,"covered":covered,"bestt":bestt,"topics":sdf.copy(),"engine":engine}
        if "report" in st.session_state:
            r=st.session_state.report
            st.subheader("5. Syllabus coverage report")
            a,b,c,d=st.columns(4)
            a.metric("Syllabus topics",len(r["topics"])); b.metric("Questions",len(r["mapping"]))
            c.metric("Estimated syllabus coverage",f"{100*r['covered'].mean():.1f}%")
            d.metric("Questions aligned",f"{100*(r['mapping']['Similarity']>=threshold).mean():.1f}%")
            st.caption(f"Engine: {r['engine']}. Topic coverage is the share of syllabus topic entries with at least one question match above threshold {threshold:.2f}.")
            x,y=st.columns(2)
            with x: st.dataframe(r["units"],use_container_width=True,hide_index=True)
            with y: st.plotly_chart(px.bar(r["units"],x="Unit",y="Coverage (%)",range_y=[0,100]),use_container_width=True)
            st.markdown("**Question-to-syllabus mapping**")
            st.dataframe(r["mapping"],use_container_width=True,hide_index=True,
              column_config={"Similarity":st.column_config.ProgressColumn(min_value=0,max_value=1,format="%.2f")})
            missing=[{"Unit":r["topics"].iloc[i]["Unit"],"Uncovered topic":r["topics"].iloc[i]["Topic (rephrased)"],"Best similarity":round(float(r["bestt"][i]),3)} for i in range(len(r["topics"])) if not r["covered"][i]]
            if missing: st.warning(f"{len(missing)} topic(s) are below the match threshold."); st.dataframe(pd.DataFrame(missing),use_container_width=True,hide_index=True)
            else: st.success("All syllabus topics have at least one match above threshold.")
            marks=pd.to_numeric(r["mapping"]["Marks"],errors="coerce").fillna(0)
            if marks.sum()>0:
                pct=100*marks[r["mapping"]["Similarity"]>=threshold].sum()/marks.sum()
                st.metric("Marks-weighted question alignment",f"{pct:.1f}%")
            st.download_button("Download question mapping CSV",r["mapping"].to_csv(index=False).encode(),"question_syllabus_mapping.csv","text/csv")
            st.download_button("Download unit coverage CSV",r["units"].to_csv(index=False).encode(),"unit_coverage_report.csv","text/csv")
else:
    st.info("Upload both documents to begin. Formats: searchable PDF, DOCX, TXT or Markdown. Scanned PDFs need OCR.")
    st.markdown("AI rephrasing uses the OpenAI API. Without a key, fallback extraction is available but does not paraphrase. Review all rewritten content and matches before official academic use.")
st.divider()
st.caption("Academic decision-support prototype. AI may misread tables, equations, subparts and technical meaning; faculty review is required.")
