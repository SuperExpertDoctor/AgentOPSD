from types import SimpleNamespace

from examples.agentopsd_trainer.single_env import AlfworldBatch, WebshopBatch


class Shop:
    def __init__(self, **kwargs):
        self.server = kwargs.get("server") or SimpleNamespace(goals=list(range(600)), user_sessions={})
        self.calls = []

    def get_available_actions(self):
        return {"has_search_bar": True, "clickables": ["search", "buy now"]}

    def reset(self, session):
        self.server.user_sessions[session] = []
        return f"task {session}", None

    def step(self, action):
        self.calls.append(action)
        return "done", 0.75, True, {}

    def close(self):
        pass


def test_webshop_groups_and_terminal_freeze():
    batch = WebshopBatch(Shop, SimpleNamespace(batch_size=2, group_size=2, seed=4))
    obs, _ = batch.reset()
    assert obs[0] == obs[1] and obs[2] == obs[3] and obs[0] != obs[2]
    assert all(int(o.split()[1]) >= 500 for o in obs)
    assert len({id(e.server.user_sessions) for e in batch.slots}) == 4
    actions = ["click[buy now]"] * 4
    assert batch.step(actions)[1] == [0.75] * 4
    assert batch.step(actions)[1] == [0.0] * 4
    assert len(batch.slots[0].calls) == 1
    batch.reset()
    assert batch.step(actions)[1] == [0.75] * 4


def test_webshop_rejects_unavailable_or_special_commands():
    batch = WebshopBatch(Shop, SimpleNamespace(batch_size=1, group_size=4, seed=4))
    obs, _ = batch.reset()
    actions, valid = batch.project(
        ["click[missing]", "search[<a>]", "search[  ]", "search[blue shirt]"], [1] * 4
    )
    assert valid == [0, 0, 0, 1]
    assert actions[-1] == "search[blue shirt]"
    next_obs, rewards, _, _ = batch.step(actions)
    assert next_obs[:3] == obs[:3]
    assert rewards == [0, 0, 0, 0.75]


def test_webshop_projects_raw_query_or_label_without_forcing_an_assistant_prefix():
    batch = WebshopBatch(Shop, SimpleNamespace(batch_size=1, group_size=1, seed=4))
    _, infos = batch.reset()
    assert infos[0]["available_actions"]["clickables"] == ["buy now"]
    assert batch.project(["click[search]"], [1]) == ([""], [0])
    assert "assistant_prefix" not in infos[0]
    batch.slots[0].get_available_actions = lambda: {"has_search_bar": True, "clickables": ["search"]}
    batch.reset()
    assert batch.parse(["red hiking shoes"]) == (["search[red hiking shoes]"], [1])
    assert batch.parse(["<think>\n\n</think>\n\nQuery: red hiking shoes"]) == (["search[red hiking shoes]"], [1])
    assert batch.parse(["Query: "]) == ([""], [0])
    assert batch.parse(["<think>test</think><action>search[shoes]</action>"]) == (["search[shoes]"], [1])
    batch.slots[0].get_available_actions = lambda: {"has_search_bar": False, "clickables": ["buy now"]}
    info = batch.reset()[1][0]
    assert "assistant_prefix" not in info
    assert info["choice_labels"] == ["a"]
    assert batch.parse(["a"]) == (["click[buy now]"], [1])
    assert batch.parse(["<think>\n\n</think>\n\nChoice:a"]) == (["click[buy now]"], [1])
    assert batch.parse(["Choice:1"]) == ([""], [0])


def test_alfworld_command_membership_is_measured_before_the_transition():
    batch = AlfworldBatch.__new__(AlfworldBatch)
    batch.done = [False, False]
    batch.commands = [["look"], ["look"]]

    def step(actions):
        infos = {"admissible_commands": [["inventory"], ["inventory"]], "won": [False, False]}
        return ["next room"] * 2, [0, 0], [False, False], infos

    batch.env = SimpleNamespace(step=step)
    _, _, rewards, _, infos = batch.step(["look", "inventory"])
    assert [info["is_action_admissible"] for info in infos] == [True, False]
    assert rewards == [0.0, 0.0]
