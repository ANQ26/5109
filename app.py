import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import List, Dict, Optional, Any
from datetime import datetime
import time

from src.models import (
    Agent,
    Event,
    Sentiment,
    SocialRole,
    EventCategory,
    OpinionSnapshot,
    TippingPoint,
)
from src.simulation_engine import (
    SimulationEngine,
    SimulationResult,
    SimulationStepResult,
    run_simulation,
    create_simulation_engine,
    get_simulation_engine_factory,
)
from src.data_collector import mock_event_generator
from src.agent_system import AgentFactory, get_agent_factory
from src.opinion_engine import (
    get_influence_calculator,
    get_tipping_point_detector,
)
from src.core import SeedManager
from config import config

st.set_page_config(
    page_title="社会舆情演化预测沙盘",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "simulation_seed" not in st.session_state:
    st.session_state.simulation_seed = None

if "last_used_seed" not in st.session_state:
    st.session_state.last_used_seed = None

SENTIMENT_COLORS = {
    "strong_oppose": "#DC2626",
    "oppose": "#EF4444",
    "neutral": "#9CA3AF",
    "support": "#22C55E",
    "strong_support": "#16A34A",
}

SENTIMENT_LABELS = {
    "strong_oppose": "强烈反对",
    "oppose": "反对",
    "neutral": "中立",
    "support": "支持",
    "strong_support": "强烈支持",
}

ROLE_LABELS = {
    SocialRole.ORDINARY_CITIZEN: "普通市民",
    SocialRole.OPINION_LEADER: "意见领袖",
    SocialRole.MEDIA: "媒体",
    SocialRole.EXPERT: "专家",
    SocialRole.ACTIVIST: "活动家",
    SocialRole.SKEPTIC: "怀疑论者",
}

if "simulation_running" not in st.session_state:
    st.session_state.simulation_running = False

if "simulation_result" not in st.session_state:
    st.session_state.simulation_result = None

if "current_step_result" not in st.session_state:
    st.session_state.current_step_result = None

if "step_history" not in st.session_state:
    st.session_state.step_history = []

if "selected_event" not in st.session_state:
    st.session_state.selected_event = None


def create_sentiment_pie_chart(snapshot: OpinionSnapshot, title: str = "情绪分布") -> go.Figure:
    labels = [SENTIMENT_LABELS[k] for k in SENTIMENT_COLORS.keys()]
    values = [
        snapshot.strong_oppose,
        snapshot.oppose,
        snapshot.neutral,
        snapshot.support,
        snapshot.strong_support,
    ]
    colors = list(SENTIMENT_COLORS.values())
    
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                marker_colors=colors,
                textinfo="label+percent",
                textposition="outside",
            )
        ]
    )
    
    fig.update_layout(
        title=title,
        showlegend=True,
        height=400,
    )
    
    return fig


def create_sentiment_area_chart(snapshots: List[OpinionSnapshot]) -> go.Figure:
    steps = [s.step for s in snapshots]
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=[s.strong_oppose for s in snapshots],
            name="强烈反对",
            fill="tonexty",
            line=dict(color=SENTIMENT_COLORS["strong_oppose"]),
            stackgroup="one",
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=[s.oppose for s in snapshots],
            name="反对",
            fill="tonexty",
            line=dict(color=SENTIMENT_COLORS["oppose"]),
            stackgroup="one",
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=[s.neutral for s in snapshots],
            name="中立",
            fill="tonexty",
            line=dict(color=SENTIMENT_COLORS["neutral"]),
            stackgroup="one",
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=[s.support for s in snapshots],
            name="支持",
            fill="tonexty",
            line=dict(color=SENTIMENT_COLORS["support"]),
            stackgroup="one",
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=[s.strong_support for s in snapshots],
            name="强烈支持",
            fill="tonexty",
            line=dict(color=SENTIMENT_COLORS["strong_support"]),
            stackgroup="one",
        )
    )
    
    fig.update_layout(
        title="情绪分布随时间变化",
        xaxis_title="仿真步骤",
        yaxis_title="智能体数量",
        height=400,
        hovermode="x unified",
    )
    
    return fig


def create_average_opinion_chart(snapshots: List[OpinionSnapshot]) -> go.Figure:
    steps = [s.step for s in snapshots]
    avg_opinions = [s.average_opinion for s in snapshots]
    polarizations = [s.opinion_polarization for s in snapshots]
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=avg_opinions,
            name="平均观点",
            line=dict(color="#3B82F6", width=3),
            mode="lines+markers",
        ),
        secondary_y=False,
    )
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=polarizations,
            name="极化程度",
            line=dict(color="#F59E0B", width=2, dash="dot"),
        ),
        secondary_y=True,
    )
    
    fig.update_layout(
        title="平均观点与极化程度趋势",
        xaxis_title="仿真步骤",
        height=400,
    )
    
    fig.update_yaxes(
        title_text="平均观点",
        range=[-2.5, 2.5],
        secondary_y=False,
        tickvals=[-2, -1, 0, 1, 2],
        ticktext=["强烈反对", "反对", "中立", "支持", "强烈支持"],
    )
    
    fig.update_yaxes(
        title_text="极化程度",
        range=[0, 1],
        secondary_y=True,
    )
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    
    return fig


def create_engagement_chart(snapshots: List[OpinionSnapshot]) -> go.Figure:
    steps = [s.step for s in snapshots]
    engagement = [s.engagement_rate for s in snapshots]
    spread = [s.spread_rate for s in snapshots]
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Bar(
            x=steps,
            y=engagement,
            name="互动率",
            marker_color="#8B5CF6",
            opacity=0.7,
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=spread,
            name="传播率",
            line=dict(color="#EC4899", width=3),
            mode="lines+markers",
        )
    )
    
    fig.update_layout(
        title="互动率与传播率",
        xaxis_title="仿真步骤",
        yaxis_title="比率",
        height=350,
        barmode="group",
    )
    
    return fig


def create_influencers_bar_chart(influencers: List[Dict]) -> go.Figure:
    names = [inf["agent_name"] for inf in influencers]
    scores = [inf["influence_score"] for inf in influencers]
    roles = [ROLE_LABELS.get(inf["role"], inf["role"]) for inf in influencers]
    
    colors = []
    for inf in influencers:
        opinion = inf["current_opinion"]
        if opinion <= -2:
            colors.append(SENTIMENT_COLORS["strong_oppose"])
        elif opinion == -1:
            colors.append(SENTIMENT_COLORS["oppose"])
        elif opinion == 0:
            colors.append(SENTIMENT_COLORS["neutral"])
        elif opinion == 1:
            colors.append(SENTIMENT_COLORS["support"])
        else:
            colors.append(SENTIMENT_COLORS["strong_support"])
    
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"角色: {role}<br>影响力: {score:.2f}" for role, score in zip(roles, scores)],
            hovertemplate="%{text}",
        )
    )
    
    fig.update_layout(
        title="关键影响者排名",
        xaxis_title="影响力分数",
        yaxis_title="智能体",
        height=400,
        yaxis=dict(autorange="reversed"),
    )
    
    return fig


def create_tipping_points_timeline(
    tipping_points: List[TippingPoint],
    snapshots: List[OpinionSnapshot],
) -> go.Figure:
    steps = [s.step for s in snapshots]
    avg_opinions = [s.average_opinion for s in snapshots]
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=avg_opinions,
            name="平均观点",
            line=dict(color="#3B82F6", width=2),
            mode="lines",
        )
    )
    
    for tp in tipping_points:
        fig.add_vline(
            x=tp.step,
            line_dash="dash",
            line_color="#EF4444",
            line_width=2,
            annotation_text=f"步骤 {tp.step}: 引爆点",
            annotation_position="top",
        )
    
    fig.update_layout(
        title="引爆点时间线",
        xaxis_title="仿真步骤",
        yaxis_title="平均观点",
        height=350,
    )
    
    fig.update_yaxes(
        range=[-2.5, 2.5],
        tickvals=[-2, -1, 0, 1, 2],
        ticktext=["强烈反对", "反对", "中立", "支持", "强烈支持"],
    )
    
    return fig


def render_sidebar():
    with st.sidebar:
        st.title("⚙️ 仿真配置")
        
        st.subheader("智能体设置")
        num_agents = st.slider(
            "智能体数量",
            min_value=10,
            max_value=100,
            value=30,
            help="参与仿真的AI智能体总数",
        )
        
        max_steps = st.slider(
            "仿真步数",
            min_value=5,
            max_value=50,
            value=24,
            help="仿真运行的总步骤数",
        )
        
        st.subheader("🔧 高级设置")
        
        use_custom_seed = st.checkbox(
            "使用固定种子（可复现）",
            value=False,
            help="启用后可以输入固定的随机种子，确保每次仿真结果一致",
        )
        
        seed = None
        if use_custom_seed:
            seed_input = st.number_input(
                "随机种子",
                min_value=1,
                max_value=2**31 - 1,
                value=st.session_state.last_used_seed or 42,
                help="固定的随机数种子，用于复现仿真结果",
            )
            seed = int(seed_input)
            st.session_state.simulation_seed = seed
        
        if st.session_state.last_used_seed:
            st.info(f"上次使用的种子: {st.session_state.last_used_seed}")
        
        st.subheader("角色分布")
        
        col1, col2 = st.columns(2)
        
        with col1:
            citizen_pct = st.slider("普通市民", 0, 100, 65)
            leader_pct = st.slider("意见领袖", 0, 100, 5)
            media_pct = st.slider("媒体", 0, 100, 8)
        
        with col2:
            expert_pct = st.slider("专家", 0, 100, 7)
            activist_pct = st.slider("活动家", 0, 100, 8)
            skeptic_pct = st.slider("怀疑论者", 0, 100, 7)
        
        total = citizen_pct + leader_pct + media_pct + expert_pct + activist_pct + skeptic_pct
        
        if total != 100:
            st.warning(f"角色分布总和为 {total}%，将自动调整")
        
        role_distribution = {
            SocialRole.ORDINARY_CITIZEN: citizen_pct / 100,
            SocialRole.OPINION_LEADER: leader_pct / 100,
            SocialRole.MEDIA: media_pct / 100,
            SocialRole.EXPERT: expert_pct / 100,
            SocialRole.ACTIVIST: activist_pct / 100,
            SocialRole.SKEPTIC: skeptic_pct / 100,
        }
        
        st.subheader("事件设置")
        
        use_preset = st.checkbox("使用预设事件", value=True)
        
        custom_events = []
        if not use_preset:
            st.info("从预设事件库中选择或创建自定义事件")
            selected_presets = st.multiselect(
                "选择预设事件",
                options=[e["title"] for e in mock_event_generator.PRESET_EVENTS],
                default=[mock_event_generator.PRESET_EVENTS[0]["title"]],
            )
            
            if selected_presets:
                for title in selected_presets:
                    for preset in mock_event_generator.PRESET_EVENTS:
                        if preset["title"] == title:
                            st.write(f"**{title}**")
                            st.write(preset["description"][:100] + "...")
        
        st.divider()
        
        st.subheader("关于")
        st.markdown("""
        **社会舆情演化预测沙盘**
        
        基于多智能体仿真和大语言模型技术，
        模拟社会舆情的传播与演化过程。
        """)
        
        return {
            "num_agents": num_agents,
            "max_steps": max_steps,
            "role_distribution": role_distribution,
            "use_preset": use_preset,
            "seed": seed,
        }


def render_dashboard():
    st.title("📊 社会舆情演化预测沙盘")
    
    config = render_sidebar()
    
    tab1, tab2, tab3 = st.tabs(["🎮 仿真控制", "📈 结果分析", "📋 智能体详情"])
    
    with tab1:
        render_simulation_control(config)
    
    with tab2:
        render_results_analysis()
    
    with tab3:
        render_agent_details()


def render_simulation_control(config: Dict):
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 当前事件")
        
        preset_events = mock_event_generator.PRESET_EVENTS
        
        event_options = ["随机生成"] + [e["title"] for e in preset_events]
        
        selected_title = st.selectbox(
            "选择仿真事件",
            options=event_options,
            index=0,
            key="event_selector",
        )
        
        if selected_title != "随机生成":
            for preset in preset_events:
                if preset["title"] == selected_title:
                    st.markdown(f"""
                    **标题:** {preset['title']}
                    
                    **描述:** {preset['description']}
                    
                    **来源:** {preset['source']}
                    
                    **类别:** {preset['category']}
                    
                    **媒体覆盖:** {preset['media_coverage']:.0%}
                    """)
                    break
        else:
            st.info("将随机生成事件进行仿真")
    
    with col2:
        st.subheader("⚡ 快速预览")
        
        seed = config.get("seed")
        role_distribution = config.get("role_distribution")
        
        if seed is not None:
            SeedManager.reset_global(seed)
        
        agent_factory = get_agent_factory(
            seed_manager=SeedManager.get_global(),
            role_distribution=role_distribution,
        )
        preview_agents = agent_factory.create_agents(count=config["num_agents"])
        
        role_counts = {}
        for agent in preview_agents:
            role_label = ROLE_LABELS.get(agent.role, agent.role.value)
            role_counts[role_label] = role_counts.get(role_label, 0) + 1
        
        role_df = pd.DataFrame({
            "角色": list(role_counts.keys()),
            "数量": list(role_counts.values()),
        })
        
        st.dataframe(role_df, hide_index=True, use_container_width=True)
        
        st.metric("总智能体数", len(preview_agents))
        
        if seed is not None:
            st.info(f"使用种子: {seed}")
    
    st.divider()
    
    col_start, col_stop, col_status = st.columns([1, 1, 2])
    
    with col_start:
        start_button = st.button(
            "🚀 开始仿真",
            type="primary",
            disabled=st.session_state.simulation_running,
            use_container_width=True,
        )
    
    with col_stop:
        stop_button = st.button(
            "⏹️ 停止仿真",
            disabled=not st.session_state.simulation_running,
            use_container_width=True,
        )
    
    progress_placeholder = st.empty()
    chart_placeholder = st.empty()
    metrics_placeholder = st.empty()
    
    if start_button and not st.session_state.simulation_running:
        st.session_state.simulation_running = True
        st.session_state.step_history = []
        st.session_state.current_step_result = None
        
        seed = config.get("seed")
        if seed is not None:
            st.session_state.last_used_seed = seed
        
        events = []
        if selected_title != "随机生成":
            for preset in preset_events:
                if preset["title"] == selected_title:
                    from src.models import Event, EventCategory, Sentiment
                    event = Event(
                        title=preset["title"],
                        description=preset["description"],
                        category=EventCategory(preset["category"]),
                        sentiment_bias=Sentiment(preset["sentiment_bias"]),
                        source=preset["source"],
                        source_trust_score=preset["source_trust_score"],
                        reach_estimate=preset["reach_estimate"],
                        media_coverage=preset["media_coverage"],
                        related_keywords=preset.get("keywords", []),
                    )
                    events = [event]
                    break
        
        engine = create_simulation_engine(
            num_agents=config["num_agents"],
            max_steps=config["max_steps"],
            seed=seed,
        )
        
        engine.setup(initial_events=events if events else None)
        
        progress_bar = progress_placeholder.progress(0, text="初始化中...")
        
        for step_result in engine._run_generator():
            progress = step_result.step / config["max_steps"]
            progress_bar.progress(
                progress,
                text=f"正在运行步骤 {step_result.step}/{config['max_steps']}"
            )
            
            st.session_state.step_history.append(step_result)
            st.session_state.current_step_result = step_result
            
            with chart_placeholder.container():
                if engine.state and engine.state.snapshots:
                    snapshots = engine.state.snapshots
                    col_chart1, col_chart2 = st.columns(2)
                    
                    with col_chart1:
                        fig = create_sentiment_pie_chart(snapshots[-1])
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col_chart2:
                        if len(snapshots) > 1:
                            fig = create_average_opinion_chart(snapshots)
                            st.plotly_chart(fig, use_container_width=True)
            
            with metrics_placeholder.container():
                m1, m2, m3, m4 = st.columns(4)
                
                current_snap = step_result.snapshot
                
                with m1:
                    st.metric(
                        "平均观点",
                        f"{current_snap.average_opinion:.2f}",
                        delta=None,
                    )
                
                with m2:
                    st.metric(
                        "极化程度",
                        f"{current_snap.opinion_polarization:.1%}",
                    )
                
                with m3:
                    st.metric(
                        "互动次数",
                        step_result.interactions_count,
                    )
                
                with m4:
                    if step_result.new_tipping_point:
                        st.metric(
                            "⚠️ 引爆点",
                            "检测到!",
                            delta_color="inverse",
                        )
                    else:
                        st.metric(
                            "引爆点",
                            "未检测",
                        )
            
            time.sleep(0.3)
        
        st.session_state.simulation_result = engine.get_result()
        st.session_state.simulation_running = False
        
        progress_bar.progress(1.0, text="✅ 仿真完成!")
        st.success("仿真运行完成！请切换到'结果分析'标签页查看详细结果。")


def render_results_analysis():
    if st.session_state.simulation_result is None:
        st.info("请先运行仿真，暂无结果数据。")
        return
    
    result = st.session_state.simulation_result
    
    st.header("📊 仿真结果分析")
    
    summary = result.final_summary
    
    st.subheader("📈 整体概览")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "总步骤数",
            summary["total_steps"],
        )
    
    with col2:
        st.metric(
            "总互动数",
            summary["total_interactions"],
        )
    
    with col3:
        st.metric(
            "引爆点数",
            summary["detected_tipping_points"],
            delta_color="inverse" if summary["detected_tipping_points"] > 0 else "off",
        )
    
    with col4:
        st.metric(
            "最终平均观点",
            f"{summary['final_average_opinion']:.2f}",
        )
    
    st.divider()
    
    tab_charts = st.tabs(["情绪分布", "趋势分析", "引爆点", "影响者"])
    
    with tab_charts[0]:
        col_pie, col_area = st.columns(2)
        
        with col_pie:
            final_snap = result.snapshots[-1] if result.snapshots else None
            if final_snap:
                fig = create_sentiment_pie_chart(final_snap, "最终情绪分布")
                st.plotly_chart(fig, use_container_width=True)
        
        with col_area:
            if len(result.snapshots) > 1:
                fig = create_sentiment_area_chart(result.snapshots)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab_charts[1]:
        col_avg, col_eng = st.columns(2)
        
        with col_avg:
            fig = create_average_opinion_chart(result.snapshots)
            st.plotly_chart(fig, use_container_width=True)
        
        with col_eng:
            fig = create_engagement_chart(result.snapshots)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab_charts[2]:
        if result.tipping_points:
            col_tp_chart, col_tp_table = st.columns(2)
            
            with col_tp_chart:
                fig = create_tipping_points_timeline(
                    result.tipping_points,
                    result.snapshots,
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col_tp_table:
                st.subheader("引爆点详情")
                
                tp_data = []
                for tp in result.tipping_points:
                    tp_data.append({
                        "步骤": tp.step,
                        "描述": tp.description[:100] + "..." if len(tp.description) > 100 else tp.description,
                        "观点偏移": f"{tp.opinion_shift_magnitude:+.2f}",
                        "置信度": f"{tp.confidence:.1%}",
                    })
                
                if tp_data:
                    tp_df = pd.DataFrame(tp_data)
                    st.dataframe(tp_df, hide_index=True, use_container_width=True)
        else:
            st.info("本次仿真中未检测到明显的引爆点。")
        
        risk = summary.get("tipping_point_risk", {})
        if risk:
            st.subheader("风险评估")
            
            col_r1, col_r2, col_r3 = st.columns(3)
            
            with col_r1:
                st.metric(
                    "即时风险",
                    f"{risk.get('imminent_risk', 0):.1%}",
                    delta_color="inverse" if risk.get('imminent_risk', 0) > 0.5 else "off",
                )
            
            with col_r2:
                st.metric(
                    "短期风险",
                    f"{risk.get('short_term_risk', 0):.1%}",
                )
            
            with col_r3:
                st.metric(
                    "综合风险评分",
                    f"{risk.get('overall_risk_score', 0):.1%}",
                    delta_color="inverse" if risk.get('overall_risk_score', 0) > 0.5 else "off",
                )
    
    with tab_charts[3]:
        if result.key_influencers:
            col_inf_chart, col_inf_table = st.columns(2)
            
            with col_inf_chart:
                fig = create_influencers_bar_chart(result.key_influencers)
                st.plotly_chart(fig, use_container_width=True)
            
            with col_inf_table:
                st.subheader("影响者详情")
                
                inf_data = []
                for inf in result.key_influencers:
                    opinion_value = inf["current_opinion"]
                    if opinion_value <= -2:
                        opinion_label = "强烈反对"
                    elif opinion_value == -1:
                        opinion_label = "反对"
                    elif opinion_value == 0:
                        opinion_label = "中立"
                    elif opinion_value == 1:
                        opinion_label = "支持"
                    else:
                        opinion_label = "强烈支持"
                    
                    inf_data.append({
                        "名称": inf["agent_name"],
                        "角色": ROLE_LABELS.get(inf["role"], inf["role"]),
                        "影响力": f"{inf['influence_score']:.2f}",
                        "当前观点": opinion_label,
                        "社交连接": inf["connection_count"],
                    })
                
                inf_df = pd.DataFrame(inf_data)
                st.dataframe(inf_df, hide_index=True, use_container_width=True)


def render_agent_details():
    if st.session_state.simulation_result is None:
        st.info("请先运行仿真以查看智能体详情。")
        return
    
    result = st.session_state.simulation_result
    agents = result.state.agents if result.state else []
    
    st.header("👥 智能体详情")
    
    role_filter = st.selectbox(
        "按角色筛选",
        options=["全部"] + [ROLE_LABELS[role] for role in SocialRole],
    )
    
    filtered_agents = agents
    if role_filter != "全部":
        filtered_agents = [
            a for a in agents
            if ROLE_LABELS.get(a.role) == role_filter
        ]
    
    agent_data = []
    for agent in filtered_agents:
        opinion_value = agent.current_opinion.value
        if opinion_value <= -2:
            opinion_label = "强烈反对"
            opinion_color = SENTIMENT_COLORS["strong_oppose"]
        elif opinion_value == -1:
            opinion_label = "反对"
            opinion_color = SENTIMENT_COLORS["oppose"]
        elif opinion_value == 0:
            opinion_label = "中立"
            opinion_color = SENTIMENT_COLORS["neutral"]
        elif opinion_value == 1:
            opinion_label = "支持"
            opinion_color = SENTIMENT_COLORS["support"]
        else:
            opinion_label = "强烈支持"
            opinion_color = SENTIMENT_COLORS["strong_support"]
        
        agent_data.append({
            "名称": agent.name,
            "角色": ROLE_LABELS.get(agent.role, agent.role.value),
            "当前观点": opinion_label,
            "观点强度": f"{agent.opinion_strength:.0%}",
            "影响力": f"{agent.influence_score:.0%}",
            "活跃度": f"{agent.activity_level:.0%}",
            "社交连接": len(agent.social_connections),
            "互动次数": agent.interaction_count,
        })
    
    if agent_data:
        agent_df = pd.DataFrame(agent_data)
        st.dataframe(agent_df, hide_index=True, use_container_width=True)
    
    st.divider()
    
    st.subheader("📊 人格特征分布")
    
    if agents:
        personalities = {
            "开放性": [a.personality.openness for a in agents],
            "尽责性": [a.personality.conscientiousness for a in agents],
            "外向性": [a.personality.extraversion for a in agents],
            "亲和性": [a.personality.agreeableness for a in agents],
            "神经质": [a.personality.neuroticism for a in agents],
        }
        
        fig = go.Figure()
        
        for trait_name, values in personalities.items():
            fig.add_trace(
                go.Box(
                    y=values,
                    name=trait_name,
                    boxmean=True,
                )
            )
        
        fig.update_layout(
            title="大五人格特征分布",
            yaxis_title="分数 (0-1)",
            height=400,
        )
        
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    render_dashboard()
