# app.py
# ViralTube Optimizer - AI-powered YouTube SEO & viral content generator
# Run with: streamlit run app.py

import re
import json
from typing import Optional, List, Dict, Any

import streamlit as st
import requests
from openai import OpenAI

# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
OPENAI_MODEL = "mistralai/mistral-small-3.1-24b-instruct:free"

TONE_OPTIONS = [
    "Clickbait",
    "Professional",
    "Educational",
    "Storytelling",
]

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def extract_video_id(url: str) -> Optional[str]:
    """Extract the 11-character YouTube video ID from various URL formats."""
    patterns = [
        r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/|youtube\.com/v/|youtube\.com/shorts/)([a-zA-Z0-9_-]{11})",
        r"^([a-zA-Z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return None


def fetch_youtube_video_details(video_id: str, api_key: str) -> Dict[str, Any]:
    """Fetch basic video metadata using YouTube Data API v3."""
    params = {
        "part": "snippet,statistics,contentDetails",
        "id": video_id,
        "key": api_key,
    }
    resp = requests.get(f"{YOUTUBE_API_BASE}/videos", params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if not data.get("items"):
        raise ValueError(f"Video not found or inaccessible: {video_id}")

    item = data["items"][0]
    snippet = item["snippet"]
    stats = item.get("statistics", {})

    return {
        "video_id": video_id,
        "title": snippet.get("title", ""),
        "description": snippet.get("description", ""),
        "channel_title": snippet.get("channelTitle", ""),
        "tags": snippet.get("tags", []),
        "published_at": snippet.get("publishedAt", ""),
        "view_count": stats.get("viewCount", "0"),
        "like_count": stats.get("likeCount", "0"),
        "comment_count": stats.get("commentCount", "0"),
    }


def fetch_transcript(video_id: str) -> Optional[str]:
    """Attempt to fetch the transcript using youtube-transcript-api."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        transcript = None
        for t in transcript_list:
            if t.language_code == "en" and not t.is_generated:
                transcript = t
                break
        if transcript is None:
            for t in transcript_list:
                if t.language_code == "en":
                    transcript = t
                    break
        if transcript is None:
            transcript = next(iter(transcript_list), None)
        if transcript is None:
            return None
        entries = transcript.fetch()
        full_text = " ".join(entry["text"] for entry in entries)
        return full_text[:12000]
    except Exception:
        return None


def search_similar_videos(query: str, api_key: str, max_results: int = 8) -> List[Dict[str, Any]]:
    """Search YouTube for high-performing videos matching the query."""
    params = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "order": "viewCount",
        "maxResults": max_results,
        "key": api_key,
    }
    resp = requests.get(f"{YOUTUBE_API_BASE}/search", params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    video_ids = [item["id"]["videoId"] for item in data.get("items", []) if "videoId" in item.get("id", {})]
    if not video_ids:
        return []

    stats_params = {
        "part": "statistics,snippet",
        "id": ",".join(video_ids),
        "key": api_key,
    }
    stats_resp = requests.get(f"{YOUTUBE_API_BASE}/videos", params=stats_params, timeout=15)
    stats_resp.raise_for_status()
    stats_data = stats_resp.json()

    results = []
    for item in stats_data.get("items", []):
        stats = item.get("statistics", {})
        snippet = item.get("snippet", {})
        results.append({
            "video_id": item["id"],
            "title": snippet.get("title", ""),
            "channel": snippet.get("channelTitle", ""),
            "views": int(stats.get("viewCount", 0)),
            "likes": int(stats.get("likeCount", 0)),
        })

    results.sort(key=lambda x: x["views"], reverse=True)
    return results[:max_results]


def build_ai_prompt(video_details, transcript, similar_videos, tone):
    """Construct a high-quality prompt for the AI model."""
    title = video_details["title"]
    description = video_details["description"][:2000] if video_details["description"] else "(no description)"
    channel = video_details["channel_title"]
    views = video_details["view_count"]

    if transcript:
        transcript_section = f"VIDEO TRANSCRIPT (excerpt):\n{transcript[:6000]}"
    else:
        transcript_section = "VIDEO TRANSCRIPT: Not available. Use title and description to infer content."

    if similar_videos:
        lines = [f'- "{v["title"]}" by {v["channel"]} ({v["views"]:,} views)' for v in similar_videos[:6]]
        competitors_section = "TOP PERFORMING SIMILAR VIDEOS:\n" + "\n".join(lines)
    else:
        competitors_section = "No competitor data available."

    prompt = f"""You are an elite YouTube growth strategist and SEO copywriter.

=== VIDEO BEING ANALYZED ===
Title: {title}
Channel: {channel}
Current Views: {views}
Description (excerpt): {description}

{transcript_section}

{competitors_section}

=== TONE REQUESTED: {tone} ===
Adapt all titles and copy to match this tone.

=== OUTPUT REQUIRED (respond in valid JSON only) ===
{{
  "titles": ["Title 1", "Title 2", "Title 3", "Title 4", "Title 5", "Title 6", "Title 7"],
  "description": "Complete YouTube description with timestamps, hashtags, link placeholders, CTA. 200-400 words.",
  "tags": ["tag1", "tag2", "... up to 20 tags, no # symbol"],
  "analysis": "3-5 sentences explaining WHY these titles and description will outperform the original."
}}

CRITICAL RULES:
- Titles MUST be under 70 characters.
- Titles must NOT be misleading.
- Tags must be actual search terms.
- Description must include timestamps.
- Output ONLY valid JSON. No markdown, no extra text.
"""
    return prompt


def call_openai(prompt: str, api_key: str) -> Dict[str, Any]:
    """Call OpenRouter/OpenAI-compatible API and parse JSON response."""
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a YouTube SEO expert. You always respond with valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.8,
        max_tokens=2500,
    )

    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise ValueError("AI returned empty response — try again or switch model")

    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"^```\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"AI returned invalid JSON: {e}\nRaw content: {content[:500]}")


# =============================================================================
# STREAMLIT UI
# =============================================================================

st.set_page_config(
    page_title="ViralTube Optimizer",
    page_icon="🚀",
    layout="wide",
)

with st.sidebar:
    st.header("🔑 API Keys")
    st.caption("Keys are stored only in this session and never logged.")

    youtube_api_key = st.text_input(
        "YouTube Data API v3 Key",
        type="password",
        placeholder="AIza...",
        help="Get one free at console.cloud.google.com",
    )

    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Get one at platform.openai.com/api-keys",
    )

    st.divider()
    st.markdown(
        """
        **Quick Setup:**
        1. [Google Cloud Console](https://console.cloud.google.com) → Enable YouTube Data API v3 → Create API Key
        2. [OpenRouter](https://openrouter.ai/keys) → Create API Key
        """
    )

st.title("🚀 ViralTube Optimizer")
st.markdown("Paste a YouTube link. Get viral titles, an optimized description, tags, and a strategic analysis — powered by AI + competitor research.")

col1, col2 = st.columns([3, 1])
with col1:
    video_url = st.text_input(
        "YouTube Video URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with col2:
    tone = st.selectbox("Tone", TONE_OPTIONS, label_visibility="collapsed")

analyze_clicked = st.button("🔍 Analyze & Generate", type="primary", use_container_width=True)

if analyze_clicked:
    if not youtube_api_key:
        st.error("❌ YouTube API key is required. Add it in the sidebar.")
        st.stop()
    if not openai_api_key:
        st.error("❌ OpenAI/OpenRouter API key is required. Add it in the sidebar.")
        st.stop()
    if not video_url.strip():
        st.error("❌ Please enter a YouTube URL.")
        st.stop()

    video_id = extract_video_id(video_url)
    if not video_id:
        st.error("❌ Could not extract a valid video ID from that URL. Check the link and try again.")
        st.stop()

    with st.status("Fetching video details...", expanded=True) as status:
        try:
            video_details = fetch_youtube_video_details(video_id, youtube_api_key)
            st.write(f"✅ Found: **{video_details['title']}** by {video_details['channel_title']}")
        except Exception as e:
            status.update(label="Failed to fetch video", state="error")
            st.error(f"❌ YouTube API error: {e}")
            st.stop()

        st.write("📝 Fetching transcript...")
        transcript = fetch_transcript(video_id)
        if transcript:
            st.write(f"✅ Transcript available ({len(transcript):,} characters)")
        else:
            st.write("⚠️ No transcript available")

        st.write("🔎 Searching for high-performing similar videos...")
        try:
            similar_videos = search_similar_videos(video_details["title"], youtube_api_key)
            if similar_videos:
                st.write(f"✅ Found {len(similar_videos)} competitor videos")
            else:
                st.write("⚠️ No similar videos found")
        except Exception as e:
            similar_videos = []
            st.write(f"⚠️ Competitor search failed: {e}")

        status.update(label="Video data collected", state="complete")

    with st.status("Generating viral content with AI...", expanded=True) as status:
        try:
            prompt = build_ai_prompt(video_details, transcript, similar_videos, tone)
            st.write("🧠 Analyzing content and crafting titles...")
            result = call_openai(prompt, openai_api_key)
            st.write("✅ Generation complete")
            status.update(label="Generation complete", state="complete")
        except Exception as e:
            status.update(label="AI generation failed", state="error")
            st.error(f"❌ OpenAI error: {e}")
            st.stop()

    st.success("✅ Analysis complete! Here are your optimized assets.")

    with st.expander("📌 Viral Titles (5-7 options)", expanded=True):
        titles = result.get("titles", [])
        if titles:
            for i, title in enumerate(titles, 1):
                col_a, col_b = st.columns([5, 1])
                with col_a:
                    st.markdown(f"**{i}.** {title}")
                with col_b:
                    st.code(title, language=None)
            st.caption("💡 Click the copy icon on any code block to copy.")
        else:
            st.warning("No titles were generated.")

    with st.expander("📝 Optimized Description", expanded=True):
        description = result.get("description", "")
        if description:
            st.code(description, language=None)
        else:
            st.warning("No description was generated.")

    with st.expander("🏷️ High-Search-Volume Tags (15-25)", expanded=True):
        tags = result.get("tags", [])
        if tags:
            tags_string = ", ".join(tags)
            st.code(tags_string, language=None)
            st.caption(f"📊 {len(tags)} tags generated.")
        else:
            st.warning("No tags were generated.")

    with st.expander("📊 Why This Will Perform Better", expanded=True):
        analysis = result.get("analysis", "")
        if analysis:
            st.markdown(analysis)
        else:
            st.warning("No analysis was generated.")

    if similar_videos:
        with st.expander("🔎 Competitor Videos Referenced", expanded=False):
            for v in similar_videos:
                st.markdown(f"- **{v['title']}** — {v['channel']} ({v['views']:,} views)")

st.divider()
st.caption("ViralTube Optimizer • AI-generated metadata should be reviewed for accuracy before publishing.")
