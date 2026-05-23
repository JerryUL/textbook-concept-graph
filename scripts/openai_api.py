import asyncio
import json

import aiohttp
from tqdm.asyncio import tqdm_asyncio

from settings import get_model_info


DEFAULT_TEMPERATURE = 0.3


class ModelAPI:
    def __init__(self, url, api_key, max_concurrent_requests=3):
        self.url = url
        self.max_retries = 2
        self.retry_delay = 2
        self.semaphore = asyncio.Semaphore(max_concurrent_requests)
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    async def send_request(self, session, payload):
        async with self.semaphore:
            try:
                async with session.post(
                    self.url,
                    headers=self.headers,
                    data=json.dumps(payload),
                ) as response:
                    response.raise_for_status()
                    return await response.json()
            except aiohttp.ClientError as exc:
                print(f"请求失败: {exc}")
                return None

    async def get_response(
        self,
        session,
        user_input,
        model,
        format="json_object",
    ):
        payload = {
            "model": model,
            "temperature": DEFAULT_TEMPERATURE,
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": user_input},
            ],
        }
        if format:
            payload["response_format"] = {"type": format}

        for retry_index in range(self.max_retries):
            response = await self.send_request(session, payload)
            if response is not None:
                assistant_output = response["choices"][0]["message"]["content"]
                if format == "json_object":
                    assistant_output = json.loads(assistant_output)
                return assistant_output
            if retry_index < self.max_retries - 1:
                print(f"出错了，等待 {self.retry_delay} 秒后重试...")
                await asyncio.sleep(self.retry_delay)

        return ""

    async def send(
        self,
        user_inputs,
        model,
        format="json_object",
    ):
        async with aiohttp.ClientSession() as session:
            tasks = [
                self.get_response(
                    session=session,
                    user_input=user_input,
                    model=model,
                    format=format,
                )
                for user_input in user_inputs
            ]
            return await tqdm_asyncio.gather(*tasks)


async def get_model_res(
    user_inputs,
    model,
    format="json_object",
):
    api = ModelAPI(*get_model_info(model))
    return await api.send(
        user_inputs=user_inputs,
        model=model,
        format=format,
    )
